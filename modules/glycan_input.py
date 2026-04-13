"""
GlycoAntibody Studio - Glycan Input & Feature Extraction
糖鎖配列の入力パース、バリデーション、構造特徴量の抽出

対応入力形式:
  - SMILES（既存互換）
  - GlyTouCan ID（例: G00051MO）
  - IUPAC-condensed（例: Neu5Ac(a2-6)GalNAc）
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── 糖鎖モノサッカライド定義 ────────────────────────────────────────

# 主要な単糖とその物理化学的性質
MONOSACCHARIDE_DB = {
    "Glc":    {"charge": 0, "hydroxyl": 5, "acetyl": False, "sialic": False, "deoxy": False},
    "Gal":    {"charge": 0, "hydroxyl": 5, "acetyl": False, "sialic": False, "deoxy": False},
    "Man":    {"charge": 0, "hydroxyl": 5, "acetyl": False, "sialic": False, "deoxy": False},
    "GlcNAc": {"charge": 0, "hydroxyl": 3, "acetyl": True,  "sialic": False, "deoxy": False},
    "GalNAc": {"charge": 0, "hydroxyl": 3, "acetyl": True,  "sialic": False, "deoxy": False},
    "Fuc":    {"charge": 0, "hydroxyl": 4, "acetyl": False, "sialic": False, "deoxy": True},
    "Neu5Ac": {"charge": -1, "hydroxyl": 4, "acetyl": True,  "sialic": True,  "deoxy": False},
    "Neu5Gc": {"charge": -1, "hydroxyl": 5, "acetyl": True,  "sialic": True,  "deoxy": False},
    "Xyl":    {"charge": 0, "hydroxyl": 4, "acetyl": False, "sialic": False, "deoxy": False},
    "GlcA":   {"charge": -1, "hydroxyl": 4, "acetyl": False, "sialic": False, "deoxy": False},
}

# 既知の TACA (Tumor-Associated Carbohydrate Antigen) モチーフ
TACA_MOTIFS = {
    "Tn":        {"pattern": ["GalNAc"], "description": "GalNAc-α-O-Ser/Thr"},
    "STn":       {"pattern": ["Neu5Ac", "GalNAc"], "description": "Neu5Ac-α2,6-GalNAc"},
    "TF":        {"pattern": ["Gal", "GalNAc"], "description": "Gal-β1,3-GalNAc (Thomsen-Friedenreich)"},
    "Lewis_X":   {"pattern": ["Gal", "GlcNAc", "Fuc"], "description": "Gal-β1,4(Fuc-α1,3)GlcNAc"},
    "Lewis_Y":   {"pattern": ["Fuc", "Gal", "GlcNAc", "Fuc"], "description": "Fuc-α1,2-Gal-β1,4(Fuc-α1,3)GlcNAc"},
    "sLewis_X":  {"pattern": ["Neu5Ac", "Gal", "GlcNAc", "Fuc"], "description": "Sialyl Lewis X"},
    "sLewis_A":  {"pattern": ["Neu5Ac", "Gal", "GlcNAc", "Fuc"], "description": "Sialyl Lewis A"},
    "Globo_H":   {"pattern": ["Fuc", "Gal", "GalNAc", "Gal", "Gal", "Glc"], "description": "Globo-H hexasaccharide"},
    "LacNAc":    {"pattern": ["Gal", "GlcNAc"], "description": "N-Acetyllactosamine repeat unit"},
    "High_Man":  {"pattern": ["Man", "Man", "Man"], "description": "High-mannose type"},
}


@dataclass
class GlycanFeatures:
    """糖鎖の構造特徴量ベクトル。CDR3生成モデルへの入力として使用。"""

    # 基本情報
    input_format: str = ""          # "smiles", "glytoucan", "iupac"
    raw_input: str = ""
    smiles: str = ""                # 正規化後のSMILES

    # 組成特徴量
    n_monosaccharides: int = 0      # 単糖の数
    n_branches: int = 0             # 分岐数
    total_hydroxyl: int = 0         # 水酸基の総数
    total_charge: int = 0           # 総電荷
    has_sialic_acid: bool = False   # シアル酸を含むか
    has_fucose: bool = False        # フコースを含むか
    has_acetyl: bool = False        # アセチル基を含むか
    n_lacnac_repeats: int = 0       # LacNAc繰り返し数

    # TACA分類
    matched_motifs: list = field(default_factory=list)
    primary_motif: str = "unknown"

    # CDR3生成用の正規化特徴量ベクトル（0-1スケール）
    feature_vector: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_format": self.input_format,
            "smiles": self.smiles,
            "n_monosaccharides": self.n_monosaccharides,
            "n_branches": self.n_branches,
            "total_hydroxyl": self.total_hydroxyl,
            "total_charge": self.total_charge,
            "has_sialic_acid": self.has_sialic_acid,
            "has_fucose": self.has_fucose,
            "has_acetyl": self.has_acetyl,
            "n_lacnac_repeats": self.n_lacnac_repeats,
            "primary_motif": self.primary_motif,
            "matched_motifs": self.matched_motifs,
        }


# ── Input Parsing & Validation ──────────────────────────────────────

def parse_glycan_input(raw_input: str) -> GlycanFeatures:
    """
    糖鎖入力を自動判定してパース・特徴量化する。

    Parameters
    ----------
    raw_input : str
        糖鎖の入力文字列（SMILES, GlyTouCan ID, IUPAC-condensed）

    Returns
    -------
    GlycanFeatures
        抽出された特徴量
    """
    raw = raw_input.strip()
    if not raw:
        raise ValueError("Empty glycan input")

    fmt = _detect_input_format(raw)
    logger.info("Detected glycan input format: %s", fmt)

    if fmt == "glytoucan":
        smiles = _resolve_glytoucan(raw)
    elif fmt == "iupac":
        smiles, monosaccharides = _parse_iupac(raw)
        features = _extract_features_from_composition(monosaccharides, smiles, fmt, raw)
        return features
    else:
        smiles = raw

    features = _extract_features_from_smiles(smiles, fmt, raw)
    return features


def _detect_input_format(raw: str) -> str:
    """入力形式を自動判定する。"""
    # GlyTouCan ID: G + 英数字8文字
    if re.match(r'^G\d{5}[A-Z]{2}$', raw):
        return "glytoucan"

    # IUPAC-condensed: 単糖名を含む（例: Gal, GlcNAc, Neu5Ac）
    iupac_sugars = "|".join(MONOSACCHARIDE_DB.keys())
    if re.search(rf'({iupac_sugars})', raw):
        return "iupac"

    # SMILES（デフォルト）
    return "smiles"


def validate_glycan_input(raw_input: str) -> tuple:
    """
    入力の妥当性を検証する。

    Returns
    -------
    tuple[bool, str]
        (有効か, エラーメッセージ)
    """
    raw = raw_input.strip()
    if not raw:
        return False, "入力が空です"

    fmt = _detect_input_format(raw)

    if fmt == "smiles":
        from modules.utils import validate_smiles
        if not validate_smiles(raw):
            return False, "無効なSMILES文字列です"
        return True, ""

    if fmt == "glytoucan":
        if not re.match(r'^G\d{5}[A-Z]{2}$', raw):
            return False, "GlyTouCan IDの形式が正しくありません（例: G00051MO）"
        return True, ""

    if fmt == "iupac":
        iupac_sugars = set(MONOSACCHARIDE_DB.keys())
        found = [s for s in iupac_sugars if s in raw]
        if not found:
            return False, "認識可能な単糖名が見つかりません"
        return True, ""

    return False, "入力形式を判定できません"


# ── GlyTouCan Resolution ────────────────────────────────────────────

def _resolve_glytoucan(glytoucan_id: str) -> str:
    """
    GlyTouCan IDからSMILES等の構造表現を取得する。

    Note: Streamlit Cloud版ではAPIアクセスが制限される場合があるため、
    主要なTACAのローカルマッピングを持つ。
    """
    # 主要TACA のローカルマッピング
    GLYTOUCAN_MAP = {
        "G00051MO": "OC[C@H]1OC(O)[C@@H](O)[C@@H](NC(C)=O)[C@@H]1O",  # Tn antigen
        "G43275WF": "OC[C@H]1OC(O)[C@@H](O)[C@@H](NC(C)=O)[C@@H]1OC1OC(C(O)=O)CC(O)(C1O)C(O)CO",  # STn
        "G97036YS": "OC[C@H]1OC(O)[C@@H](O[C@@H]2OC(CO)[C@H](O)[C@H](O)[C@H]2O)[C@@H](NC(C)=O)[C@@H]1O",  # TF
    }

    smiles = GLYTOUCAN_MAP.get(glytoucan_id.upper())
    if smiles:
        logger.info("Resolved GlyTouCan %s from local mapping", glytoucan_id)
        return smiles

    # API フォールバック（将来拡張ポイント）
    try:
        import requests
        url = f"https://api.glytoucan.org/sparql/retrieve/{glytoucan_id}"
        resp = requests.get(url, timeout=10)
        if resp.ok:
            logger.info("Resolved GlyTouCan %s via API", glytoucan_id)
            return resp.text.strip()
    except Exception as e:
        logger.warning("GlyTouCan API lookup failed: %s", e)

    raise ValueError(f"GlyTouCan ID '{glytoucan_id}' を解決できませんでした")


# ── IUPAC-condensed Parsing ─────────────────────────────────────────

def _parse_iupac(iupac_str: str) -> tuple:
    """
    IUPAC-condensed形式から単糖組成を抽出する。

    Returns
    -------
    tuple[str, list[str]]
        (推定SMILES, 単糖名リスト)
    """
    monosaccharides = []
    for sugar_name in MONOSACCHARIDE_DB:
        count = len(re.findall(sugar_name, iupac_str))
        monosaccharides.extend([sugar_name] * count)

    # 分岐数の推定（括弧の数）
    n_branches = iupac_str.count("(") - iupac_str.count("a") // 2

    # SMILES推定（組成ベースのルックアップ）
    smiles = _composition_to_smiles(monosaccharides)

    return smiles, monosaccharides


def _composition_to_smiles(monosaccharides: list) -> str:
    """組成からSMILESを推定する（既知パターンマッチング）。"""
    composition = sorted(monosaccharides)
    comp_key = ",".join(composition)

    KNOWN_SMILES = {
        "GalNAc": "OC[C@H]1OC(O)[C@@H](O)[C@@H](NC(C)=O)[C@@H]1O",
        "GalNAc,Neu5Ac": "OC[C@H]1OC(O)[C@@H](O)[C@@H](NC(C)=O)[C@@H]1OC1OC(C(O)=O)CC(O)(C1O)C(O)CO",
        "Gal,GalNAc": "OC[C@H]1OC(O)[C@@H](O[C@@H]2OC(CO)[C@H](O)[C@H](O)[C@H]2O)[C@@H](NC(C)=O)[C@@H]1O",
    }

    return KNOWN_SMILES.get(comp_key, "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")


# ── Feature Extraction ──────────────────────────────────────────────

def _extract_features_from_smiles(smiles: str, fmt: str, raw: str) -> GlycanFeatures:
    """SMILES文字列から糖鎖特徴量を抽出する。"""
    features = GlycanFeatures(input_format=fmt, raw_input=raw, smiles=smiles)

    # SMILES構造解析
    features.n_monosaccharides = _count_sugar_rings(smiles)
    features.n_branches = smiles.count("(") // 2
    features.total_hydroxyl = smiles.count("O") - smiles.count("OC")
    features.has_sialic_acid = "C(O)=O" in smiles and "NC" in smiles
    features.has_fucose = smiles.count("C") > 6 and "O)[C@@H]1C" in smiles
    features.has_acetyl = "NC(C)=O" in smiles or "NC(=O)C" in smiles
    features.total_charge = -1 if features.has_sialic_acid else 0

    # TACAモチーフマッチング
    features.matched_motifs = _match_taca_motifs(smiles, features)
    features.primary_motif = features.matched_motifs[0] if features.matched_motifs else "unknown"

    # 特徴量ベクトル生成
    features.feature_vector = _build_feature_vector(features)

    return features


def _extract_features_from_composition(
    monosaccharides: list, smiles: str, fmt: str, raw: str
) -> GlycanFeatures:
    """単糖組成リストから特徴量を抽出する。"""
    features = GlycanFeatures(input_format=fmt, raw_input=raw, smiles=smiles)

    features.n_monosaccharides = len(monosaccharides)
    features.n_branches = max(0, len(monosaccharides) - 2)

    total_oh = 0
    total_charge = 0
    for sugar in monosaccharides:
        props = MONOSACCHARIDE_DB.get(sugar, {})
        total_oh += props.get("hydroxyl", 0)
        total_charge += props.get("charge", 0)
        if props.get("sialic"):
            features.has_sialic_acid = True
        if sugar == "Fuc":
            features.has_fucose = True
        if props.get("acetyl"):
            features.has_acetyl = True

    features.total_hydroxyl = total_oh
    features.total_charge = total_charge

    # LacNAc繰り返し
    gal_count = monosaccharides.count("Gal")
    glcnac_count = monosaccharides.count("GlcNAc")
    features.n_lacnac_repeats = min(gal_count, glcnac_count)

    features.matched_motifs = _match_taca_motifs(smiles, features)
    features.primary_motif = features.matched_motifs[0] if features.matched_motifs else "unknown"
    features.feature_vector = _build_feature_vector(features)

    return features


def _count_sugar_rings(smiles: str) -> int:
    """SMILESから糖環の数を概算する。"""
    # C1...C1 パターン（6員環）
    ring_count = len(re.findall(r'C[^)]{4,20}1', smiles))
    return max(1, ring_count)


def _match_taca_motifs(smiles: str, features: GlycanFeatures) -> list:
    """既知のTACAモチーフとのマッチングを行う。"""
    matched = []

    if features.has_acetyl and not features.has_sialic_acid and features.n_monosaccharides == 1:
        matched.append("Tn")
    if features.has_sialic_acid and features.has_acetyl and features.n_monosaccharides <= 3:
        matched.append("STn")
    if features.n_monosaccharides == 2 and features.has_acetyl and not features.has_sialic_acid:
        matched.append("TF")
    if features.has_fucose and features.has_sialic_acid:
        matched.append("sLewis_X")
    elif features.has_fucose and features.n_monosaccharides >= 3:
        matched.append("Lewis_X")
    if features.n_lacnac_repeats >= 2:
        matched.append("poly_LacNAc")
    if features.total_hydroxyl > 15 and features.n_monosaccharides >= 5:
        matched.append("High_Man")

    if not matched:
        matched.append("generic_glycan")

    return matched


def _build_feature_vector(features: GlycanFeatures) -> list:
    """CDR3生成モデル用の正規化特徴量ベクトルを構築する。"""
    return [
        min(features.n_monosaccharides / 10.0, 1.0),       # サイズ
        min(features.n_branches / 5.0, 1.0),                # 分岐度
        min(features.total_hydroxyl / 30.0, 1.0),           # 水酸基密度
        (features.total_charge + 2) / 4.0,                  # 電荷（正規化）
        1.0 if features.has_sialic_acid else 0.0,           # シアル酸
        1.0 if features.has_fucose else 0.0,                 # フコース
        1.0 if features.has_acetyl else 0.0,                 # アセチル基
        min(features.n_lacnac_repeats / 3.0, 1.0),          # LacNAc反復
    ]

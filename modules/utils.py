"""
GlycoAntibody Studio - Utility Functions (Streamlit Cloud Version)
RDKit / ANARCI 非依存版。Pure Python のフォールバック実装のみ使用。
"""

from __future__ import annotations

import io
import logging
import re
from typing import Optional

import numpy as np
import pandas as pd
import requests
from Bio.SeqUtils.ProtParam import ProteinAnalysis

logger = logging.getLogger(__name__)

# ── SMILES Validation ───────────────────────────────────────────────

def validate_smiles(smiles: str) -> bool:
    """
    SMILES文字列の妥当性を検証する（正規表現ベース）。

    Parameters
    ----------
    smiles : str
        検証対象のSMILES文字列

    Returns
    -------
    bool
        有効な場合True
    """
    if not smiles or not smiles.strip():
        return False
    return _validate_smiles_regex(smiles.strip())


def _validate_smiles_regex(smiles: str) -> bool:
    """Pure Python の SMILES 簡易バリデーション。"""
    # 許容文字パターン（原子記号、結合、環番号、分岐、立体化学）
    allowed = re.compile(
        r'^[A-Za-z0-9@+\-\[\]\(\)\.\#\=\\/\:%]+$'
    )
    if not allowed.match(smiles):
        return False

    # 括弧の対応チェック
    depth_round = 0
    depth_square = 0
    for ch in smiles:
        if ch == '(':
            depth_round += 1
        elif ch == ')':
            depth_round -= 1
        elif ch == '[':
            depth_square += 1
        elif ch == ']':
            depth_square -= 1
        if depth_round < 0 or depth_square < 0:
            return False

    return depth_round == 0 and depth_square == 0


# ── CSV Parsing ─────────────────────────────────────────────────────

def parse_candidates_csv(
    uploaded_file,
    seq_column: str = "cdr3_seq",
) -> Optional[pd.DataFrame]:
    """
    アップロードされたCSVファイルをパースし、CDR3候補配列を抽出する。

    Parameters
    ----------
    uploaded_file : UploadedFile
        StreamlitのUploadedFileオブジェクト
    seq_column : str
        CDR3配列が格納されている列名（デフォルト: 'cdr3_seq'）

    Returns
    -------
    Optional[pd.DataFrame]
        パース結果のDataFrame。seq_column が見つからない場合はNone。
    """
    if uploaded_file is None:
        return None

    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        logger.error("CSV parsing failed: %s", e)
        return None

    # カラム名の正規化（空白除去、小文字化）
    df.columns = df.columns.str.strip().str.lower()
    target_col = seq_column.lower()

    if target_col not in df.columns:
        # 類似カラム名を探す（cdr3, sequence, seq など）
        candidates = [c for c in df.columns if "cdr3" in c or "seq" in c]
        if candidates:
            logger.info("Column '%s' not found; using '%s'", target_col, candidates[0])
            df = df.rename(columns={candidates[0]: target_col})
        else:
            logger.error("No sequence column found in CSV. Columns: %s", list(df.columns))
            return None

    # 配列バリデーション
    df[target_col] = df[target_col].astype(str).str.strip().str.upper()
    valid_mask = df[target_col].apply(_is_valid_amino_acid_seq)
    n_invalid = (~valid_mask).sum()
    if n_invalid > 0:
        logger.warning("Removed %d rows with invalid amino acid sequences", n_invalid)
    df = df[valid_mask].reset_index(drop=True)

    # candidate_id の付与（なければ生成）
    if "candidate_id" not in df.columns:
        df["candidate_id"] = [f"CAN_{i + 1:03d}" for i in range(len(df))]

    return df


def _is_valid_amino_acid_seq(seq: str) -> bool:
    """アミノ酸配列の妥当性を検証する。"""
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return len(seq) >= 3 and all(c in valid_aa for c in seq)


# ── PDB Utilities ───────────────────────────────────────────────────

# トラスツズマブFab構造 (PDB: 1N8Z) の参照配列
TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
    "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)

TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSG"
    "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)


def search_refined_pdb(
    pdb_id: str = "1N8Z",
    timeout: int = 10,
) -> Optional[str]:
    """
    RCSB PDBからPDBファイルを取得する。

    Parameters
    ----------
    pdb_id : str
        PDB ID（デフォルト: 1N8Z = Trastuzumab Fab）
    timeout : int
        リクエストタイムアウト（秒）

    Returns
    -------
    Optional[str]
        PDBファイルの内容文字列。取得失敗時はNone。
    """
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        logger.info("Successfully fetched PDB: %s", pdb_id)
        return response.text
    except requests.RequestException as e:
        logger.error("Failed to fetch PDB %s: %s", pdb_id, e)
        return None


def fetch_pdb_structure(pdb_id: str) -> Optional[str]:
    """PDB構造をmmCIF形式で取得する。"""
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        logger.error("Failed to fetch mmCIF %s: %s", pdb_id, e)
        return None


# ── Sequence Analysis ───────────────────────────────────────────────

def compute_hydrophobicity(sequence: str) -> float:
    """
    Kyte-Doolittle法による平均疎水性（GRAVY）を算出する。

    Parameters
    ----------
    sequence : str
        アミノ酸配列

    Returns
    -------
    float
        GRAVY値（正 = 疎水的、負 = 親水的）
    """
    try:
        analysis = ProteinAnalysis(sequence)
        return analysis.gravy()
    except Exception:
        # 手動フォールバック
        kd_scale = {
            'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
            'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
            'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
            'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
        }
        values = [kd_scale.get(aa, 0.0) for aa in sequence.upper()]
        return np.mean(values) if values else 0.0


def compute_isoelectric_point(sequence: str) -> float:
    """等電点を算出する。"""
    try:
        analysis = ProteinAnalysis(sequence)
        return analysis.isoelectric_point()
    except Exception:
        return 0.0


def compute_molecular_weight(sequence: str) -> float:
    """分子量（Da）を算出する。"""
    try:
        analysis = ProteinAnalysis(sequence)
        return analysis.molecular_weight()
    except Exception:
        # 平均アミノ酸分子量による概算
        return len(sequence) * 110.0


# ── CDR Annotation ──────────────────────────────────────────────────

def annotate_cdr_regions(
    vh_sequence: str,
    scheme: str = "imgt",
) -> Optional[dict]:
    """
    位置ベースのCDR領域アノテーション。

    ANARCI非依存版。トラスツズマブの既知配列位置に基づいて
    CDR領域を推定する。

    Parameters
    ----------
    vh_sequence : str
        VH鎖のアミノ酸配列
    scheme : str
        ナンバリングスキーム（参考情報として保持）

    Returns
    -------
    Optional[dict]
        CDR1, CDR2, CDR3 の配列を含む辞書
    """
    if not vh_sequence or len(vh_sequence) < 90:
        logger.warning("VH sequence too short for CDR annotation: %d aa", len(vh_sequence))
        return None

    # トラスツズマブ VH の概略 CDR 位置（Kabat/IMGT 混合近似）
    # VH 全長約120残基を前提とした位置推定
    seq_len = len(vh_sequence)

    # 配列長に応じた比率ベースの位置推定
    cdr_positions = {
        "CDR1": (int(seq_len * 0.20), int(seq_len * 0.29)),  # ~25-35
        "CDR2": (int(seq_len * 0.38), int(seq_len * 0.47)),  # ~46-57
        "CDR3": (int(seq_len * 0.78), int(seq_len * 0.90)),  # ~95-108
    }

    cdrs = {}
    for cdr_name, (start, end) in cdr_positions.items():
        cdrs[cdr_name] = vh_sequence[start:end]

    logger.info(
        "CDR annotation (position-based): CDR1=%s, CDR2=%s, CDR3=%s",
        cdrs["CDR1"], cdrs["CDR2"], cdrs["CDR3"],
    )
    return cdrs


# ── Glycan Utilities ────────────────────────────────────────────────

def generate_glycan_conformers(
    smiles: str,
    n_conformers: int = 20,
    random_seed: int = 42,
) -> list[int]:
    """
    糖鎖コンフォーマーIDのリストを生成する（シミュレーション版）。

    RDKit 非依存版。実際のコンフォーマー座標は生成せず、
    ドッキングシミュレーション用のIDリストのみを返す。

    Parameters
    ----------
    smiles : str
        糖鎖のSMILES表記
    n_conformers : int
        生成するコンフォーマーの数
    random_seed : int
        乱数シード（互換性のために保持）

    Returns
    -------
    list[int]
        コンフォーマーIDのリスト
    """
    logger.info(
        "Generating %d simulated conformer IDs for glycan (RDKit not available)",
        n_conformers,
    )
    return list(range(n_conformers))

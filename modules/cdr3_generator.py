"""
GlycoAntibody Studio - CDR3 Candidate Generator
糖鎖特徴量に基づくCDR3候補配列の自動生成

アプローチ:
  1. モチーフベース: 既知の抗糖鎖抗体CDR3からの頻度ベース生成
  2. ルールベース: 糖鎖の物性に合わせたアミノ酸選択規則
  3. ランダム変異: 上記テンプレートへの変異導入で多様性確保

Note:
  将来的には AbLang / IgFold 等の深層学習モデルに差し替え可能な
  インタフェース設計としている。
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from modules.glycan_input import GlycanFeatures

logger = logging.getLogger(__name__)


# ── Data Classes ────────────────────────────────────────────────────

@dataclass
class CDR3Candidate:
    """生成されたCDR3候補。"""
    sequence: str
    source: str           # "motif", "rule", "mutant"
    target_motif: str     # マッチした糖鎖モチーフ
    aromatic_ratio: float = 0.0
    charged_ratio: float = 0.0
    length: int = 0
    score_hint: float = 0.0  # 事前推定スコア（高いほど有望）

    def __post_init__(self):
        self.length = len(self.sequence)
        if self.length > 0:
            self.aromatic_ratio = sum(1 for aa in self.sequence if aa in "FWY") / self.length
            self.charged_ratio = sum(1 for aa in self.sequence if aa in "DERK") / self.length


@dataclass
class GeneratorConfig:
    """CDR3生成の設定。"""
    n_candidates: int = 30          # 生成候補数
    min_length: int = 6             # CDR3最小長
    max_length: int = 18            # CDR3最大長
    n_motif_based: int = 10         # モチーフベース生成数
    n_rule_based: int = 10          # ルールベース生成数
    n_mutants: int = 10             # ランダム変異生成数
    mutation_rate: float = 0.2      # 変異導入率
    random_seed: int = 42


# ── 既知の抗糖鎖抗体 CDR3 テンプレートデータベース ──────────────────

# 糖鎖モチーフ別の既知CDR-H3配列と出現頻度の高いアミノ酸
ANTI_GLYCAN_CDR3_DB = {
    "Tn": {
        "templates": [
            "ARDYYGSSY", "ARGYYGSSW", "ARDYGSSYW",
            "AKDYGSSY", "ARGYYGSSY", "ARDYYGMDV",
        ],
        "preferred_aa": "YWSGDAR",     # Tyr, Trp はCH-π/水素結合に重要
        "avoid_aa": "PILV",             # 疎水性脂肪族は糖鎖結合に不利
        "optimal_length": (8, 12),
    },
    "STn": {
        "templates": [
            "ARDRGYSYYW", "AREYSNYW", "AKDYGSSWY",
            "ARDYYDSSGYW", "ARSYGSWYW", "ARGYSSGWYFDV",
        ],
        "preferred_aa": "YWRDSG",
        "avoid_aa": "PILV",
        "optimal_length": (9, 14),
    },
    "TF": {
        "templates": [
            "ASGYYDSSGW", "ARDLGVSYW", "ARWGGDGFYAMDY",
            "AREDYYAMDV", "AREYSNYVGMDV", "ARGWGGY",
        ],
        "preferred_aa": "YSWGDN",
        "avoid_aa": "PIL",
        "optimal_length": (8, 14),
    },
    "Lewis_X": {
        "templates": [
            "ARDPRGYSW", "ARDRGYSYYW", "ARQWLGYW",
            "AQVGATYAMDY", "ARDYYGSSY", "ARSYGSW",
        ],
        "preferred_aa": "YWRGDS",
        "avoid_aa": "CPIL",
        "optimal_length": (9, 15),
    },
    "sLewis_X": {
        "templates": [
            "ARDRGYSYYW", "AREYSNYVGMDV", "ARDYYDSSGYW",
            "ARGYYGSSW", "ARDPRGYSW", "ARGYSSGWYFDV",
        ],
        "preferred_aa": "YWRDGSN",
        "avoid_aa": "PIL",
        "optimal_length": (10, 16),
    },
    "generic_glycan": {
        "templates": [
            "ARDYYGSSY", "ARSYGSW", "ARGWGGY",
            "AKDYGSSWY", "ASGYYDSSGW", "AREDYYAMDV",
        ],
        "preferred_aa": "YSWGDA",
        "avoid_aa": "CPIL",
        "optimal_length": (7, 13),
    },
}


# ── Main Generator ──────────────────────────────────────────────────

class CDR3CandidateGenerator:
    """
    糖鎖特徴量に基づいてCDR3候補を自動生成するクラス。

    3種類の生成戦略を組み合わせる:
      1. モチーフベース: 既知テンプレートの直接使用
      2. ルールベース:  糖鎖物性に適合するアミノ酸組成で de novo 生成
      3. 変異ベース:   テンプレートへのランダム変異で多様性を確保

    Parameters
    ----------
    config : GeneratorConfig, optional
        生成設定
    """

    def __init__(self, config: Optional[GeneratorConfig] = None):
        self.config = config or GeneratorConfig()
        self._rng = np.random.default_rng(self.config.random_seed)

    def generate(self, glycan_features: GlycanFeatures) -> list:
        """
        糖鎖特徴量からCDR3候補を生成する。

        Parameters
        ----------
        glycan_features : GlycanFeatures
            parse_glycan_input() の出力

        Returns
        -------
        list[CDR3Candidate]
            生成されたCDR3候補リスト
        """
        motif = glycan_features.primary_motif
        db_entry = ANTI_GLYCAN_CDR3_DB.get(motif, ANTI_GLYCAN_CDR3_DB["generic_glycan"])

        candidates = []

        # Strategy 1: モチーフベース（テンプレート直接使用）
        motif_candidates = self._generate_motif_based(db_entry, motif)
        candidates.extend(motif_candidates)

        # Strategy 2: ルールベース（de novo 組成設計）
        rule_candidates = self._generate_rule_based(glycan_features, db_entry, motif)
        candidates.extend(rule_candidates)

        # Strategy 3: 変異ベース（テンプレート変異）
        mutant_candidates = self._generate_mutants(db_entry, motif)
        candidates.extend(mutant_candidates)

        # 重複除去
        seen = set()
        unique = []
        for c in candidates:
            if c.sequence not in seen:
                seen.add(c.sequence)
                unique.append(c)

        # 事前スコアリング（ヒューリスティック）
        for c in unique:
            c.score_hint = self._compute_score_hint(c, glycan_features)

        # スコア順にソート
        unique.sort(key=lambda c: c.score_hint, reverse=True)

        logger.info(
            "Generated %d unique CDR3 candidates for motif '%s' "
            "(motif:%d, rule:%d, mutant:%d)",
            len(unique), motif,
            len(motif_candidates), len(rule_candidates), len(mutant_candidates),
        )

        return unique

    # ── Strategy 1: Motif-based ─────────────────────────────────────

    def _generate_motif_based(self, db_entry: dict, motif: str) -> list:
        """既知テンプレートをそのまま候補として使用。"""
        candidates = []
        for template in db_entry["templates"][:self.config.n_motif_based]:
            candidates.append(CDR3Candidate(
                sequence=template,
                source="motif",
                target_motif=motif,
            ))
        return candidates

    # ── Strategy 2: Rule-based ──────────────────────────────────────

    def _generate_rule_based(
        self, glycan_features: GlycanFeatures, db_entry: dict, motif: str
    ) -> list:
        """糖鎖物性に基づくアミノ酸選択規則で de novo 生成。"""
        candidates = []
        preferred = db_entry["preferred_aa"]
        avoid = set(db_entry["avoid_aa"])
        min_len, max_len = db_entry["optimal_length"]

        # 糖鎖特徴量に基づくアミノ酸重み調整
        weights = self._compute_aa_weights(glycan_features, preferred, avoid)

        for _ in range(self.config.n_rule_based):
            length = self._rng.integers(min_len, max_len + 1)
            seq = self._weighted_random_sequence(length, weights)
            # CDR3はARで始まることが多い
            if len(seq) >= 4:
                seq = "AR" + seq[2:]
            candidates.append(CDR3Candidate(
                sequence=seq,
                source="rule",
                target_motif=motif,
            ))

        return candidates

    def _compute_aa_weights(
        self, features: GlycanFeatures, preferred: str, avoid: set
    ) -> dict:
        """糖鎖の物性に応じてアミノ酸の選択確率を調整する。"""
        all_aa = "ACDEFGHIKLMNPQRSTVWY"
        weights = {}

        for aa in all_aa:
            w = 1.0
            if aa in preferred:
                w *= 3.0
            if aa in avoid:
                w *= 0.1

            # 糖鎖が荷電している → 反対電荷のAAを優遇
            if features.total_charge < 0 and aa in "RKH":
                w *= 2.0
            elif features.total_charge > 0 and aa in "DE":
                w *= 2.0

            # 水酸基が多い → H結合ドナー/アクセプターを優遇
            if features.total_hydroxyl > 10 and aa in "STNQY":
                w *= 1.5

            # シアル酸あり → 芳香族（CH-π相互作用）を優遇
            if features.has_sialic_acid and aa in "WYF":
                w *= 2.0

            # 大きい糖鎖 → 長めのCDR3、Gly（柔軟性）を追加
            if features.n_monosaccharides >= 4 and aa == "G":
                w *= 1.5

            weights[aa] = w

        return weights

    def _weighted_random_sequence(self, length: int, weights: dict) -> str:
        """重み付きランダムでアミノ酸配列を生成。"""
        aas = list(weights.keys())
        probs = np.array([weights[aa] for aa in aas])
        probs = probs / probs.sum()
        return "".join(self._rng.choice(aas, size=length, p=probs))

    # ── Strategy 3: Mutation-based ──────────────────────────────────

    def _generate_mutants(self, db_entry: dict, motif: str) -> list:
        """テンプレートにランダム変異を導入して多様性を確保。"""
        candidates = []
        templates = db_entry["templates"]
        preferred = db_entry["preferred_aa"]

        for _ in range(self.config.n_mutants):
            template = templates[self._rng.integers(len(templates))]
            mutant = self._mutate(template, preferred)
            candidates.append(CDR3Candidate(
                sequence=mutant,
                source="mutant",
                target_motif=motif,
            ))

        return candidates

    def _mutate(self, sequence: str, preferred_aa: str) -> str:
        """配列にランダム変異を導入する。"""
        seq = list(sequence)
        n_mutations = max(1, int(len(seq) * self.config.mutation_rate))

        for _ in range(n_mutations):
            pos = self._rng.integers(len(seq))
            # 70%の確率で preferred AA から選択
            if self._rng.random() < 0.7 and preferred_aa:
                seq[pos] = preferred_aa[self._rng.integers(len(preferred_aa))]
            else:
                seq[pos] = "ACDEFGHIKLMNPQRSTVWY"[self._rng.integers(20)]

        return "".join(seq)

    # ── Score Hint ──────────────────────────────────────────────────

    def _compute_score_hint(
        self, candidate: CDR3Candidate, features: GlycanFeatures
    ) -> float:
        """
        事前推定スコアを計算する（高いほど有望）。

        糖鎖結合に重要な要素をヒューリスティックに評価:
          - 芳香族残基（CH-π相互作用）
          - 極性残基（水素結合ネットワーク）
          - 適切な長さ
          - 電荷相補性
        """
        score = 0.0
        seq = candidate.sequence

        # 芳香族残基ボーナス（Tyr, Trp が糖鎖認識に重要）
        score += candidate.aromatic_ratio * 3.0

        # 極性残基ボーナス（Ser, Thr, Asn で水素結合）
        polar = sum(1 for aa in seq if aa in "STNQ") / max(len(seq), 1)
        score += polar * 2.0

        # 長さペナルティ（短すぎ・長すぎ）
        optimal_len = 10
        len_penalty = abs(len(seq) - optimal_len) * 0.1
        score -= len_penalty

        # 電荷相補性ボーナス
        seq_charge = sum(1 for aa in seq if aa in "RK") - sum(1 for aa in seq if aa in "DE")
        if features.total_charge < 0 and seq_charge > 0:
            score += 1.0
        elif features.total_charge == 0 and abs(seq_charge) <= 1:
            score += 0.5

        # モチーフベースボーナス（既知テンプレートは実績あり）
        if candidate.source == "motif":
            score += 1.5

        return round(score, 3)

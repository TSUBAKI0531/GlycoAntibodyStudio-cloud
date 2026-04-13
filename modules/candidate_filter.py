"""
GlycoAntibody Studio - CDR3 Candidate Filter
生成されたCDR3候補のフィルタリング（developability評価）

フィルタ基準:
  - 長さ制約
  - 疎水性（GRAVY）
  - 芳香族残基比率
  - 電荷バランス
  - 問題モチーフの回避（N-X-S/T、脱アミド、酸化、開裂サイト等）
  - ポリリピート回避
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from modules.cdr3_generator import CDR3Candidate

logger = logging.getLogger(__name__)


# ── 問題モチーフ定義 ────────────────────────────────────────────────

# 避けるべきアミノ酸モチーフ
LIABILITY_MOTIFS = {
    "deamidation":   {"patterns": ["NG", "NS", "NT", "NN"], "severity": "medium", "description": "脱アミド化リスク"},
    "isomerization": {"patterns": ["DG", "DS", "DT"],       "severity": "medium", "description": "異性化リスク"},
    "oxidation":     {"patterns": ["MW"],                    "severity": "low",    "description": "酸化リスク（Met-Trp）"},
    "cleavage":      {"patterns": ["DP"],                    "severity": "high",   "description": "酸性条件での開裂リスク"},
    "glycosylation": {"patterns": [],                        "severity": "high",   "description": "N-X-S/T グリコシル化モチーフ"},
    "poly_basic":    {"patterns": [],                        "severity": "medium", "description": "ポリベーシック配列（非特異結合リスク）"},
    "poly_repeat":   {"patterns": [],                        "severity": "low",    "description": "アミノ酸ポリリピート"},
}


@dataclass
class FilterConfig:
    """フィルタリングの設定パラメータ。"""
    min_length: int = 6
    max_length: int = 18
    max_hydrophobicity: float = 1.0     # GRAVY上限
    min_hydrophobicity: float = -3.0    # GRAVY下限
    max_aromatic_ratio: float = 0.5     # 芳香族残基比率の上限
    max_charge_abs: int = 4             # 絶対電荷の上限
    check_liabilities: bool = True      # 問題モチーフチェック
    max_liabilities: int = 2            # 許容する問題モチーフ数
    block_high_severity: bool = True    # 高severity モチーフは即排除
    max_poly_repeat: int = 3            # 同一AA連続の上限
    top_n: Optional[int] = None         # 上位N件のみ返す


@dataclass
class FilterResult:
    """フィルタリング結果。"""
    candidate: CDR3Candidate
    passed: bool
    reject_reasons: list = field(default_factory=list)
    liabilities_found: list = field(default_factory=list)
    developability_score: float = 0.0   # 0-1、高いほど良好


# ── Main Filter ─────────────────────────────────────────────────────

class CDR3CandidateFilter:
    """
    CDR3候補の developability フィルタリング。

    Parameters
    ----------
    config : FilterConfig, optional
        フィルタ設定
    """

    def __init__(self, config: Optional[FilterConfig] = None):
        self.config = config or FilterConfig()

    def filter(self, candidates: list) -> list:
        """
        CDR3候補リストをフィルタリングする。

        Parameters
        ----------
        candidates : list[CDR3Candidate]
            フィルタ対象の候補リスト

        Returns
        -------
        list[CDR3Candidate]
            フィルタを通過した候補リスト（developability_scoreでソート済み）
        """
        results = []
        for candidate in candidates:
            result = self._evaluate(candidate)
            results.append(result)

        # 通過した候補のみ抽出
        passed = [r for r in results if r.passed]
        failed = [r for r in results if not r.passed]

        # developability_score でソート
        passed.sort(key=lambda r: r.developability_score, reverse=True)

        logger.info(
            "Filter results: %d passed / %d rejected out of %d total",
            len(passed), len(failed), len(candidates),
        )

        # reject理由の集計ログ
        if failed:
            reason_counts = {}
            for r in failed:
                for reason in r.reject_reasons:
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
            logger.info("Rejection reasons: %s", reason_counts)

        # 通過候補からCDR3Candidateを抽出
        filtered = [r.candidate for r in passed]

        # top_n 制限
        if self.config.top_n and len(filtered) > self.config.top_n:
            filtered = filtered[:self.config.top_n]

        return filtered

    def filter_with_details(self, candidates: list) -> list:
        """詳細なフィルタリング結果を返す（UI表示用）。"""
        results = []
        for candidate in candidates:
            results.append(self._evaluate(candidate))
        results.sort(key=lambda r: (not r.passed, -r.developability_score))
        return results

    def _evaluate(self, candidate: CDR3Candidate) -> FilterResult:
        """個別候補の評価。"""
        seq = candidate.sequence
        reasons = []
        liabilities = []
        scores = []

        # 1. 長さチェック
        if len(seq) < self.config.min_length:
            reasons.append(f"too_short ({len(seq)} < {self.config.min_length})")
        elif len(seq) > self.config.max_length:
            reasons.append(f"too_long ({len(seq)} > {self.config.max_length})")
        else:
            # 長さスコア（最適長10付近が高い）
            len_score = 1.0 - abs(len(seq) - 10) / 10.0
            scores.append(max(0, len_score))

        # 2. 疎水性チェック
        gravy = self._compute_gravy(seq)
        if gravy > self.config.max_hydrophobicity:
            reasons.append(f"too_hydrophobic (GRAVY={gravy:.2f})")
        elif gravy < self.config.min_hydrophobicity:
            reasons.append(f"too_hydrophilic (GRAVY={gravy:.2f})")
        else:
            # 軽度の負のGRAVYが理想的（糖鎖結合に適する）
            hydro_score = 1.0 - abs(gravy + 0.5) / 2.0
            scores.append(max(0, hydro_score))

        # 3. 芳香族残基比率チェック
        if candidate.aromatic_ratio > self.config.max_aromatic_ratio:
            reasons.append(f"excess_aromatic ({candidate.aromatic_ratio:.2f})")
        else:
            # 適度な芳香族（0.15-0.30）が糖鎖結合に有利
            arom_score = 1.0 - abs(candidate.aromatic_ratio - 0.2) / 0.3
            scores.append(max(0, arom_score))

        # 4. 電荷バランスチェック
        net_charge = sum(1 for aa in seq if aa in "RKH") - sum(1 for aa in seq if aa in "DE")
        if abs(net_charge) > self.config.max_charge_abs:
            reasons.append(f"charge_imbalance (net={net_charge:+d})")
        else:
            charge_score = 1.0 - abs(net_charge) / (self.config.max_charge_abs + 1)
            scores.append(charge_score)

        # 5. 問題モチーフチェック
        if self.config.check_liabilities:
            found_liabilities = self._check_liabilities(seq)
            liabilities = found_liabilities

            high_sev = [l for l in found_liabilities if l["severity"] == "high"]
            if high_sev and self.config.block_high_severity:
                reasons.append(f"high_severity_liability ({high_sev[0]['type']})")

            if len(found_liabilities) > self.config.max_liabilities:
                reasons.append(f"too_many_liabilities ({len(found_liabilities)})")

            liability_score = 1.0 - min(len(found_liabilities) / 5.0, 1.0)
            scores.append(liability_score)

        # 6. ポリリピートチェック
        max_repeat = self._max_repeat_length(seq)
        if max_repeat > self.config.max_poly_repeat:
            reasons.append(f"poly_repeat (max={max_repeat})")
        else:
            scores.append(1.0 - max_repeat / (self.config.max_poly_repeat + 1))

        # developability スコアの統合
        dev_score = sum(scores) / max(len(scores), 1)

        return FilterResult(
            candidate=candidate,
            passed=len(reasons) == 0,
            reject_reasons=reasons,
            liabilities_found=liabilities,
            developability_score=round(dev_score, 3),
        )

    # ── Individual Checks ───────────────────────────────────────────

    @staticmethod
    def _compute_gravy(seq: str) -> float:
        """Kyte-Doolittle GRAVY 算出。"""
        kd = {
            'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
            'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
            'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
            'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
        }
        values = [kd.get(aa, 0.0) for aa in seq.upper()]
        return sum(values) / max(len(values), 1)

    @staticmethod
    def _check_liabilities(seq: str) -> list:
        """問題モチーフを検出する。"""
        found = []

        # パターンマッチ
        for liability_type, info in LIABILITY_MOTIFS.items():
            for pattern in info.get("patterns", []):
                if pattern in seq:
                    found.append({
                        "type": liability_type,
                        "pattern": pattern,
                        "severity": info["severity"],
                        "description": info["description"],
                    })

        # N-X-S/T グリコシル化モチーフ（Xはプロリン以外）
        nxst_matches = re.findall(r'N[^P][ST]', seq)
        for match in nxst_matches:
            found.append({
                "type": "glycosylation",
                "pattern": match,
                "severity": "high",
                "description": f"N-X-S/T グリコシル化モチーフ: {match}",
            })

        # ポリベーシック（R/K が3連続以上）
        if re.search(r'[RK]{3,}', seq):
            found.append({
                "type": "poly_basic",
                "pattern": re.search(r'[RK]{3,}', seq).group(),
                "severity": "medium",
                "description": "ポリベーシック配列",
            })

        return found

    @staticmethod
    def _max_repeat_length(seq: str) -> int:
        """同一アミノ酸の最大連続長を計算。"""
        if not seq:
            return 0
        max_len = 1
        current_len = 1
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                current_len += 1
                max_len = max(max_len, current_len)
            else:
                current_len = 1
        return max_len

"""
GlycoAntibody Studio - Computational Engine (Streamlit Cloud Version)
RDKit / Meeko / OpenMM 非依存版。シミュレーションモードで動作。
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from modules.utils import (
    TRASTUZUMAB_VH,
    annotate_cdr_regions,
    compute_hydrophobicity,
    generate_glycan_conformers,
    validate_smiles,
)

logger = logging.getLogger(__name__)


# ── Data Classes ────────────────────────────────────────────────────

@dataclass
class DockingResult:
    """単一ドッキング試行の結果。"""
    conformer_id: int
    raw_score: float          # AutoDock Vina raw score (kcal/mol)
    calibrated_score: float   # 補正後スコア
    h_bonds: int
    pose_rmsd: float = 0.0
    water_mediated_contacts: int = 0


@dataclass
class PipelineResult:
    """パイプライン全体の解析結果。"""
    candidate_id: str
    cdr3_seq: str
    calibrated_score: float
    hydrophobicity: float
    h_bonds: int
    molecular_weight: float = 0.0
    isoelectric_point: float = 0.0
    n_conformers_evaluated: int = 0
    best_pose_rmsd: float = 0.0
    water_mediated_contacts: int = 0
    pdb_path: Optional[str] = None
    status: str = "success"

    def to_dict(self) -> dict:
        """DataFrameへの変換用に辞書を返す。"""
        return {
            "candidate_id": self.candidate_id,
            "cdr3_seq": self.cdr3_seq,
            "calibrated_score": self.calibrated_score,
            "hydrophobicity": self.hydrophobicity,
            "h_bonds": self.h_bonds,
            "molecular_weight": self.molecular_weight,
            "isoelectric_point": self.isoelectric_point,
            "n_conformers_evaluated": self.n_conformers_evaluated,
            "best_pose_rmsd": self.best_pose_rmsd,
            "water_mediated_contacts": self.water_mediated_contacts,
            "pdb_path": self.pdb_path,
            "status": self.status,
        }


@dataclass
class EngineConfig:
    """エンジンの設定パラメータ。"""
    n_conformers: int = 20
    use_conserved_waters: bool = True
    scoring_weight_hbond: float = 1.5
    desolvation_penalty: float = 0.3
    vina_exhaustiveness: int = 8
    energy_minimization_steps: int = 500
    force_field: str = "amber14"
    random_seed: int = 42
    work_dir: Optional[str] = None


# ── Main Engine ─────────────────────────────────────────────────────

class GlycoEngine:
    """
    糖鎖標的抗体設計のための統合計算エンジン（Streamlit Cloud版）。

    パイプライン:
        1. CDR Grafting: 入力CDR3配列をトラスツズマブFWへ移植
        2. Structural Modeling: プレースホルダーPDB生成
        3. Docking Simulation: 物理化学的に妥当なスコアのシミュレーション
        4. Scoring Calibration: H結合重み付け + 脱水和コスト補正

    Note
    ----
    本バージョンは Streamlit Cloud 向けの軽量版です。
    実際のドッキング計算を行うには、ローカル環境で
    RDKit / OpenMM / AutoDock Vina をインストールしてください。

    Parameters
    ----------
    target_smiles : str
        ターゲット糖鎖のSMILES
    config : EngineConfig, optional
        エンジン設定
    """

    def __init__(
        self,
        target_smiles: str,
        config: Optional[EngineConfig] = None,
    ):
        if not validate_smiles(target_smiles):
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        self.target_smiles = target_smiles
        self.config = config or EngineConfig()
        self._work_dir = Path(
            self.config.work_dir or tempfile.mkdtemp(prefix="glyco_")
        )
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._candidate_counter = 0

        # コンフォーマーIDリストの生成（シミュレーション版）
        self._conformer_ids = generate_glycan_conformers(
            target_smiles,
            n_conformers=self.config.n_conformers,
            random_seed=self.config.random_seed,
        )
        logger.info(
            "GlycoEngine initialized (Cloud mode): target=%s, conformers=%d",
            target_smiles,
            len(self._conformer_ids),
        )

    def run_pipeline(self, cdr3_seq: str) -> dict:
        """
        単一のCDR3配列に対してフルパイプラインを実行する。

        Parameters
        ----------
        cdr3_seq : str
            CDR-H3のアミノ酸配列

        Returns
        -------
        dict
            PipelineResult.to_dict() の結果
        """
        self._candidate_counter += 1
        candidate_id = f"CAN_{self._candidate_counter:03d}"

        logger.info("Pipeline start: %s (%s)", candidate_id, cdr3_seq)

        try:
            # Step 1: CDR Grafting
            grafted_vh = self._graft_cdr3(cdr3_seq)

            # Step 2: Structural Modeling（プレースホルダー）
            pdb_path = self._build_placeholder(grafted_vh, candidate_id)

            # Step 3: Docking Simulation
            docking_results = self._simulate_docking(cdr3_seq)

            # Step 4: Select best result & compute properties
            best = self._select_best_result(docking_results)
            hydrophobicity = compute_hydrophobicity(cdr3_seq)

            from modules.utils import compute_molecular_weight, compute_isoelectric_point
            mw = compute_molecular_weight(grafted_vh)
            pi = compute_isoelectric_point(grafted_vh)

            result = PipelineResult(
                candidate_id=candidate_id,
                cdr3_seq=cdr3_seq,
                calibrated_score=best.calibrated_score,
                hydrophobicity=hydrophobicity,
                h_bonds=best.h_bonds,
                molecular_weight=mw,
                isoelectric_point=pi,
                n_conformers_evaluated=len(docking_results),
                best_pose_rmsd=best.pose_rmsd,
                water_mediated_contacts=best.water_mediated_contacts,
                pdb_path=str(pdb_path),
                status="success",
            )

        except Exception as e:
            logger.error("Pipeline failed for %s: %s", candidate_id, e)
            result = PipelineResult(
                candidate_id=candidate_id,
                cdr3_seq=cdr3_seq,
                calibrated_score=np.nan,
                hydrophobicity=np.nan,
                h_bonds=0,
                status=f"failed: {e}",
            )

        return result.to_dict()

    # ── Step 1: CDR Grafting ────────────────────────────────────────

    def _graft_cdr3(self, cdr3_seq: str) -> str:
        """
        トラスツズマブVHフレームワークにCDR-H3を移植する。

        位置ベースのCDR3置換を使用。

        Parameters
        ----------
        cdr3_seq : str
            移植するCDR-H3配列

        Returns
        -------
        str
            CDR3が置換されたVH配列
        """
        cdrs = annotate_cdr_regions(TRASTUZUMAB_VH, scheme="imgt")

        if cdrs and "CDR3" in cdrs:
            original_cdr3 = cdrs["CDR3"]
            grafted = TRASTUZUMAB_VH.replace(original_cdr3, cdr3_seq)
            logger.info(
                "CDR3 grafted: %s → %s (Δlen=%+d)",
                original_cdr3, cdr3_seq,
                len(cdr3_seq) - len(original_cdr3),
            )
            return grafted

        # フォールバック: 位置ベースの置換
        logger.warning("Using position-based CDR3 grafting")
        fw3_end = 98
        fw4_start = fw3_end + 8
        grafted = TRASTUZUMAB_VH[:fw3_end] + cdr3_seq + TRASTUZUMAB_VH[fw4_start:]
        return grafted

    # ── Step 2: Placeholder Structure ───────────────────────────────

    def _build_placeholder(self, vh_sequence: str, candidate_id: str) -> Path:
        """
        ビジュアライゼーション用プレースホルダーPDBを生成する。

        Parameters
        ----------
        vh_sequence : str
            VH鎖のアミノ酸配列
        candidate_id : str
            候補ID

        Returns
        -------
        Path
            PDBファイルのパス
        """
        pdb_path = self._work_dir / f"{candidate_id}.pdb"

        lines = [
            f"REMARK   1 Placeholder structure for {candidate_id}",
            f"REMARK   2 Cloud mode - install OpenMM for real structure modeling",
        ]
        for i, aa in enumerate(vh_sequence[:80]):
            x = i * 3.8 * np.cos(np.radians(i * 100))
            y = i * 3.8 * np.sin(np.radians(i * 100))
            z = i * 1.5
            lines.append(
                f"ATOM  {i + 1:5d}  CA  {'ALA':3s} A{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
            )
        lines.append("END")

        pdb_path.write_text("\n".join(lines))
        return pdb_path

    # ── Step 3: Docking Simulation ──────────────────────────────────

    def _simulate_docking(self, cdr3_seq: str) -> list[DockingResult]:
        """
        物理化学的に妥当な範囲のドッキングスコアをシミュレーション生成する。

        CDR3配列の物性（長さ、芳香族残基含有率、電荷）を考慮した
        スコア分布を生成。完全なランダムではなく、配列特性が
        反映されたシミュレーションを行う。

        Parameters
        ----------
        cdr3_seq : str
            CDR-H3配列（スコア分布の調整に使用）

        Returns
        -------
        list[DockingResult]
            シミュレーションされたドッキング結果
        """
        rng = np.random.default_rng(self.config.random_seed + hash(cdr3_seq) % 10000)
        n_confs = max(len(self._conformer_ids), 5)

        # 配列特性によるスコア傾向の調整
        aromatic = sum(1 for aa in cdr3_seq if aa in "FWY")
        charged = sum(1 for aa in cdr3_seq if aa in "DERK")
        seq_len = len(cdr3_seq)

        # 芳香族残基が多いほどスコアが良い傾向（CH-π相互作用）
        score_bias = -aromatic * 0.3 - charged * 0.15
        # 長いCDR3は結合面積が広い
        score_bias -= max(0, seq_len - 8) * 0.1

        results = []
        for i in range(n_confs):
            raw_score = rng.uniform(-9.5, -5.0) + score_bias * 0.5
            raw_score = np.clip(raw_score, -12.0, -3.0)

            h_bonds = rng.integers(2, 10)

            # スコア補正: H結合ボーナス + 脱水和ペナルティ
            hbond_bonus = h_bonds * 0.15 * self.config.scoring_weight_hbond
            desolv_penalty = self.config.desolvation_penalty * rng.uniform(0.5, 1.5)
            calibrated = raw_score - hbond_bonus + desolv_penalty

            results.append(
                DockingResult(
                    conformer_id=i,
                    raw_score=round(float(raw_score), 3),
                    calibrated_score=round(float(calibrated), 3),
                    h_bonds=int(h_bonds),
                    pose_rmsd=round(float(rng.uniform(0.5, 3.0)), 2),
                    water_mediated_contacts=int(rng.integers(0, 5)),
                )
            )

        return results

    def _select_best_result(self, results: list[DockingResult]) -> DockingResult:
        """最良のドッキング結果を選択する（最小calibrated_score）。"""
        if not results:
            return DockingResult(
                conformer_id=-1,
                raw_score=np.nan,
                calibrated_score=np.nan,
                h_bonds=0,
            )
        return min(results, key=lambda r: r.calibrated_score)

    # ── Cleanup ─────────────────────────────────────────────────────

    def cleanup(self):
        """一時ファイルを削除する。"""
        import shutil

        if self._work_dir.exists():
            shutil.rmtree(self._work_dir, ignore_errors=True)
            logger.info("Cleaned up work directory: %s", self._work_dir)

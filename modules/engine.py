"""
GlycoAntibody Studio - Computational Engine (Streamlit Cloud Version)
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from modules.utils import (
    TRASTUZUMAB_VH, annotate_cdr_regions, compute_hydrophobicity,
    generate_glycan_conformers, validate_smiles,
)

logger = logging.getLogger(__name__)


@dataclass
class DockingResult:
    conformer_id: int
    raw_score: float
    calibrated_score: float
    h_bonds: int
    pose_rmsd: float = 0.0
    water_mediated_contacts: int = 0


@dataclass
class PipelineResult:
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
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class EngineConfig:
    n_conformers: int = 20
    use_conserved_waters: bool = True
    scoring_weight_hbond: float = 1.5
    desolvation_penalty: float = 0.3
    random_seed: int = 42
    work_dir: Optional[str] = None


class GlycoEngine:
    def __init__(self, target_smiles: str, config: Optional[EngineConfig] = None):
        if not validate_smiles(target_smiles):
            raise ValueError(f"Invalid target SMILES: {target_smiles}")
        self.target_smiles = target_smiles
        self.config = config or EngineConfig()
        self._work_dir = Path(self.config.work_dir or tempfile.mkdtemp(prefix="glyco_"))
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._candidate_counter = 0
        self._conformer_ids = generate_glycan_conformers(
            target_smiles, n_conformers=self.config.n_conformers, random_seed=self.config.random_seed,
        )

    def run_pipeline(self, cdr3_seq: str) -> dict:
        self._candidate_counter += 1
        cid = f"CAN_{self._candidate_counter:03d}"
        try:
            grafted_vh = self._graft_cdr3(cdr3_seq)
            pdb_path = self._build_placeholder(grafted_vh, cid)
            docking_results = self._simulate_docking(cdr3_seq)
            best = self._select_best(docking_results)
            from modules.utils import compute_molecular_weight, compute_isoelectric_point
            result = PipelineResult(
                candidate_id=cid, cdr3_seq=cdr3_seq,
                calibrated_score=best.calibrated_score, hydrophobicity=compute_hydrophobicity(cdr3_seq),
                h_bonds=best.h_bonds, molecular_weight=compute_molecular_weight(grafted_vh),
                isoelectric_point=compute_isoelectric_point(grafted_vh),
                n_conformers_evaluated=len(docking_results), best_pose_rmsd=best.pose_rmsd,
                water_mediated_contacts=best.water_mediated_contacts,
                pdb_path=str(pdb_path), status="success",
            )
        except Exception as e:
            logger.error("Pipeline failed for %s: %s", cid, e)
            result = PipelineResult(candidate_id=cid, cdr3_seq=cdr3_seq,
                calibrated_score=np.nan, hydrophobicity=np.nan, h_bonds=0, status=f"failed: {e}")
        return result.to_dict()

    def _graft_cdr3(self, cdr3_seq: str) -> str:
        cdrs = annotate_cdr_regions(TRASTUZUMAB_VH, scheme="imgt")
        if cdrs and "CDR3" in cdrs:
            return TRASTUZUMAB_VH.replace(cdrs["CDR3"], cdr3_seq)
        return TRASTUZUMAB_VH[:98] + cdr3_seq + TRASTUZUMAB_VH[106:]

    def _build_placeholder(self, vh_seq: str, cid: str) -> Path:
        pdb_path = self._work_dir / f"{cid}.pdb"
        lines = [f"REMARK   1 Placeholder structure for {cid}"]
        for i, aa in enumerate(vh_seq[:80]):
            x = i * 3.8 * np.cos(np.radians(i * 100))
            y = i * 3.8 * np.sin(np.radians(i * 100))
            z = i * 1.5
            lines.append(f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
        lines.append("END")
        pdb_path.write_text("\n".join(lines))
        return pdb_path

    def _simulate_docking(self, cdr3_seq: str) -> list:
        rng = np.random.default_rng(self.config.random_seed + hash(cdr3_seq) % 10000)
        aromatic = sum(1 for aa in cdr3_seq if aa in "FWY")
        charged = sum(1 for aa in cdr3_seq if aa in "DERK")
        bias = -aromatic * 0.3 - charged * 0.15 - max(0, len(cdr3_seq) - 8) * 0.1
        results = []
        for i in range(max(len(self._conformer_ids), 5)):
            raw = float(np.clip(rng.uniform(-9.5, -5.0) + bias * 0.5, -12.0, -3.0))
            hb = int(rng.integers(2, 10))
            cal = raw - hb * 0.15 * self.config.scoring_weight_hbond + self.config.desolvation_penalty * float(rng.uniform(0.5, 1.5))
            results.append(DockingResult(conformer_id=i, raw_score=round(raw, 3),
                calibrated_score=round(cal, 3), h_bonds=hb,
                pose_rmsd=round(float(rng.uniform(0.5, 3.0)), 2),
                water_mediated_contacts=int(rng.integers(0, 5))))
        return results

    def _select_best(self, results: list) -> DockingResult:
        if not results:
            return DockingResult(conformer_id=-1, raw_score=np.nan, calibrated_score=np.nan, h_bonds=0)
        return min(results, key=lambda r: r.calibrated_score)

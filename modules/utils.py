"""
GlycoAntibody Studio - Utility Functions (Streamlit Cloud Version)
"""

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd
import requests
from Bio.SeqUtils.ProtParam import ProteinAnalysis

logger = logging.getLogger(__name__)

TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG"
    "RFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSG"
    "SGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)


def validate_smiles(smiles: str) -> bool:
    if not smiles or not smiles.strip():
        return False
    s = smiles.strip()
    if not re.match(r'^[A-Za-z0-9@+\-\[\]\(\)\.\#\=\\/\:%]+$', s):
        return False
    d_round = d_square = 0
    for ch in s:
        if ch == '(': d_round += 1
        elif ch == ')': d_round -= 1
        elif ch == '[': d_square += 1
        elif ch == ']': d_square -= 1
        if d_round < 0 or d_square < 0:
            return False
    return d_round == 0 and d_square == 0


def parse_candidates_csv(uploaded_file, seq_column: str = "cdr3_seq") -> Optional[pd.DataFrame]:
    if uploaded_file is None:
        return None
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
    except Exception:
        return None
    df.columns = df.columns.str.strip().str.lower()
    target_col = seq_column.lower()
    if target_col not in df.columns:
        candidates = [c for c in df.columns if "cdr3" in c or "seq" in c]
        if candidates:
            df = df.rename(columns={candidates[0]: target_col})
        else:
            return None
    df[target_col] = df[target_col].astype(str).str.strip().str.upper()
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    mask = df[target_col].apply(lambda s: len(s) >= 3 and all(c in valid_aa for c in s))
    df = df[mask].reset_index(drop=True)
    if "candidate_id" not in df.columns:
        df["candidate_id"] = [f"CAN_{i+1:03d}" for i in range(len(df))]
    return df


def search_refined_pdb(pdb_id: str = "1N8Z", timeout: int = 10) -> Optional[str]:
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb", timeout=timeout)
        r.raise_for_status()
        return r.text
    except Exception:
        return None


def compute_hydrophobicity(sequence: str) -> float:
    try:
        return ProteinAnalysis(sequence).gravy()
    except Exception:
        kd = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
              'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
              'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
        vals = [kd.get(aa, 0.0) for aa in sequence.upper()]
        return float(np.mean(vals)) if vals else 0.0


def compute_isoelectric_point(sequence: str) -> float:
    try:
        return ProteinAnalysis(sequence).isoelectric_point()
    except Exception:
        return 0.0


def compute_molecular_weight(sequence: str) -> float:
    try:
        return ProteinAnalysis(sequence).molecular_weight()
    except Exception:
        return len(sequence) * 110.0


def annotate_cdr_regions(vh_sequence: str, scheme: str = "imgt") -> Optional[dict]:
    if not vh_sequence or len(vh_sequence) < 90:
        return None
    n = len(vh_sequence)
    return {
        "CDR1": vh_sequence[int(n*0.20):int(n*0.29)],
        "CDR2": vh_sequence[int(n*0.38):int(n*0.47)],
        "CDR3": vh_sequence[int(n*0.78):int(n*0.90)],
    }


def generate_glycan_conformers(smiles: str, n_conformers: int = 20, random_seed: int = 42) -> list:
    return list(range(n_conformers))

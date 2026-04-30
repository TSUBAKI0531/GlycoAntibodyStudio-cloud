# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit app
streamlit run app.py
```

No lint or test commands are defined; the app is validated by running it interactively.

## Architecture

This is the **Streamlit Cloud–compatible lightweight version** of GlycoAntibody Studio. The full local version lives at `../GlycoAntibodyStudio`. The key constraint is that heavy libraries (AutoDock Vina, OpenMM, stmol) are absent or optional, so all computation uses simulation/fallback paths.

### Module Responsibilities

| File | Role |
|---|---|
| `app.py` | Streamlit UI, session_state, two input modes (Auto/CSV), 4-tab layout, Pareto front calculation |
| `modules/engine.py` | `GlycoEngine` — simulation-only 4-step pipeline; `EngineConfig`, `DockingResult`, `PipelineResult` dataclasses |
| `modules/utils.py` | SMILES validation, CSV parsing, CDR annotation (ANARCI fallback), conformer IDs, sequence analysis helpers |
| `modules/glycan_input.py` | Parses SMILES / GlyTouCan ID / IUPAC-condensed input → `GlycanFeatures` dataclass with TACA motif detection |
| `modules/cdr3_generator.py` | `CDR3CandidateGenerator` — motif-based, rule-based, and mutant CDR3 generation from `GlycanFeatures` |
| `modules/candidate_filter.py` | `CDR3CandidateFilter` — filters by hydrophobicity, length, liability motifs |
| `modules/reports.py` | `RankingReport` — Plotly/Matplotlib Pareto chart, fpdf2 PDF report (text fallback) |
| `modules/visualization.py` | `render_3d_structure()` — stmol → py3Dmol HTML embed → placeholder fallback |
| `your_modules.py` | `ComplexBuilder` (placeholder PDB via α-helix approximation), `AntibodyGraftingEngine`, `CDRSet`, `GraftResult` |

### Two Input Modes

- **Auto Generate CDR3** — glycan SMILES/ID → `glycan_input.py` → `cdr3_generator.py` → `candidate_filter.py` → existing pipeline
- **CSV Upload** — glycan SMILES + `cdr3_seq` CSV → existing pipeline (legacy flow)

Both modes converge at `_run_batch_processing()` → `GlycoEngine.run_pipeline()`.

### Simulation-Only Engine

`GlycoEngine._simulate_docking()` replaces AutoDock Vina with a seeded RNG model that incorporates aromatic/charged amino acid counts and CDR3 length as bias terms. `EngineConfig.random_seed` ensures reproducibility. No real docking or energy minimization is performed.

### Graceful Degradation Pattern

Optional imports are wrapped in `try/except ImportError` throughout. The visualization stack falls back: stmol → py3Dmol HTML embed → placeholder text. PDF generation falls back to text output. SMILES validation falls back from RDKit to regex.

## Cloud-Specific Design Decisions

- `stmol` is listed in `requirements.txt` but the engine never depends on it; py3Dmol HTML embed is the actual rendering path on Streamlit Cloud.
- `your_modules.py` generates placeholder PDB via α-helix geometry rather than calling OpenMM/PDBFixer.
- `GlycoEngine.__init__()` pre-generates conformer IDs once so per-candidate cost is O(1) in conformer generation.
- All engine logic is Streamlit-free (`GlycoEngine` does not import `st`), enabling CLI or unit-test use without a Streamlit context.

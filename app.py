"""
GlycoAntibody Studio - Main Application
糖鎖抗原を標的とした抗体設計・シミュレーションプラットフォーム

パイプライン:
  Mode A (Auto): 糖鎖入力 → CDR3候補自動生成 → フィルタリング → 評価
  Mode B (CSV):  糖鎖入力 + CDR3候補CSV → 評価（従来フロー）
"""

import logging
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from modules.engine import GlycoEngine
from modules.utils import validate_smiles, parse_candidates_csv
from modules.reports import RankingReport
from modules.visualization import render_3d_structure
from modules.glycan_input import parse_glycan_input, validate_glycan_input, GlycanFeatures
from modules.cdr3_generator import CDR3CandidateGenerator, GeneratorConfig
from modules.candidate_filter import CDR3CandidateFilter, FilterConfig
from your_modules import ComplexBuilder, AntibodyGraftingEngine

logger = logging.getLogger(__name__)

# ── Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="GlycoAntibody Studio",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Initialization ────────────────────────────────────
_DEFAULT_STATE = {
    "results_df": None,
    "running": False,
    "selected_candidate": None,
    "pdb_structures": {},
    "error_message": None,
    "glycan_features": None,
    "generated_candidates": None,
    "filtered_candidates": None,
}
for key, default in _DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helper Functions ────────────────────────────────────────────────

def _run_batch_processing(target_smiles: str, candidates_df: pd.DataFrame) -> pd.DataFrame:
    """候補CDR3配列のバッチ処理を実行する。"""
    engine = GlycoEngine(target_smiles=target_smiles)
    results = []
    progress_bar = st.progress(0, text="Initializing...")
    total = len(candidates_df)

    for idx, row in candidates_df.iterrows():
        cdr3_seq = row["cdr3_seq"]
        progress_bar.progress((idx + 1) / total, text=f"Processing {cdr3_seq} ({idx + 1}/{total})")
        try:
            result = engine.run_pipeline(cdr3_seq)
            results.append(result)
        except Exception as e:
            st.warning(f"⚠️ {cdr3_seq} の処理中にエラー: {e}")
            results.append({
                "candidate_id": f"CAN_{idx + 1:03d}", "cdr3_seq": cdr3_seq,
                "calibrated_score": np.nan, "hydrophobicity": np.nan,
                "h_bonds": np.nan, "status": "failed",
            })
    progress_bar.empty()
    return pd.DataFrame(results)


def _generate_3d_structures(results_df: pd.DataFrame, target_smiles: str) -> None:
    """全候補に対してCDR移植済み3D構造を生成する。"""
    builder = ComplexBuilder()
    grafter = AntibodyGraftingEngine()
    for _, row in results_df.iterrows():
        candidate_id = row["candidate_id"]
        try:
            h_cdrs, l_cdrs = grafter.predict_cdrs(target_smiles)
            graft_result = grafter.graft(h_cdrs, l_cdrs)
            pdb_str = builder.build_pdb(
                vh_sequence=graft_result.heavy_chain,
                ligand_smiles=target_smiles,
                vl_sequence=graft_result.light_chain,
            )
            st.session_state.pdb_structures[candidate_id] = pdb_str
        except Exception as e:
            logger.warning("PDB generation failed for %s: %s", candidate_id, e)


def _identify_pareto_front(df: pd.DataFrame) -> pd.Series:
    """パレート最適解を特定する。"""
    scores = df[["calibrated_score", "hydrophobicity"]].dropna().values
    is_pareto = np.ones(len(scores), dtype=bool)
    for i, (score_i, hydro_i) in enumerate(scores):
        if not is_pareto[i]:
            continue
        for j, (score_j, hydro_j) in enumerate(scores):
            if i == j:
                continue
            if score_j <= score_i and hydro_j <= hydro_i and (score_j < score_i or hydro_j < hydro_i):
                is_pareto[i] = False
                break
    result = pd.Series(False, index=df.index)
    valid_idx = df[["calibrated_score", "hydrophobicity"]].dropna().index
    result.loc[valid_idx] = is_pareto
    return result


# ── Sidebar ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔬 Project Setup")

    # Input Mode Selection
    input_mode = st.radio(
        "Input Mode",
        ["🤖 Auto Generate CDR3", "📄 Upload CSV"],
        help="Auto: 糖鎖配列からCDR3を自動生成\nCSV: 手動で用意したCDR3候補をアップロード",
    )

    st.divider()

    # Glycan Input（共通）
    glycan_input = st.text_input(
        "Target Glycan",
        placeholder="SMILES, GlyTouCan ID, or IUPAC-condensed",
        help="例: OC[C@H]1OC(O)[C@@H](O)[C@@H](NC(C)=O)[C@@H]1O (Tn抗原)",
    )

    # Mode-specific inputs
    uploaded_file = None
    n_candidates = 30

    if input_mode == "📄 Upload CSV":
        uploaded_file = st.file_uploader("Upload Candidates CSV", type=["csv"],
            help="CDR3配列を含むCSVファイル（cdr3_seq列が必要）")
    else:
        st.markdown("##### Generation Settings")
        n_candidates = st.slider("Number of CDR3 Candidates", min_value=10, max_value=100, value=30,
            help="自動生成するCDR3候補の数")

    st.divider()

    # Advanced Settings
    with st.expander("⚙️ Advanced Settings"):
        n_conformers = st.slider("Glycan Conformers", min_value=5, max_value=50, value=20)
        use_conserved_waters = st.checkbox("Include Conserved Waters", value=True)
        scoring_weight_hbond = st.slider("H-bond Weight", min_value=0.5, max_value=2.0, value=1.5, step=0.1)

        if input_mode == "🤖 Auto Generate CDR3":
            st.markdown("##### Filter Settings")
            max_hydrophobicity = st.slider("Max Hydrophobicity (GRAVY)", -1.0, 2.0, 1.0, 0.1)
            check_liabilities = st.checkbox("Check Liability Motifs", value=True)

    st.divider()

    # Start Button
    if input_mode == "📄 Upload CSV":
        can_start = bool(glycan_input) and uploaded_file is not None
    else:
        can_start = bool(glycan_input)

    if st.button("🚀 Start Analysis", disabled=not can_start, use_container_width=True, type="primary"):
        is_valid, err_msg = validate_glycan_input(glycan_input)
        if not is_valid:
            st.error(f"❌ {err_msg}")
        elif input_mode == "📄 Upload CSV":
            candidates_df = parse_candidates_csv(uploaded_file)
            if candidates_df is None or len(candidates_df) == 0:
                st.error("❌ CSVに有効なcdr3_seq列が見つかりません")
            else:
                st.session_state.running = True
                st.session_state.error_message = None
        else:
            st.session_state.running = True
            st.session_state.error_message = None

    if not can_start:
        st.caption("糖鎖配列を入力してください。" if input_mode == "🤖 Auto Generate CDR3" else "糖鎖配列とCSVを入力してください。")


# ── Main Content ────────────────────────────────────────────────────
st.title("🧪 GlycoAntibody Studio")
st.caption("糖鎖抗原ターゲット抗体の自動設計・解析プラットフォーム")

# ── Pipeline Execution ──────────────────────────────────────────────
if st.session_state.running:
    with st.status("⏳ Pipeline Running...", expanded=True) as status:
        try:
            # Step 0: Glycan Feature Extraction
            st.write("🔍 Analyzing glycan structure...")
            glycan_features = parse_glycan_input(glycan_input)
            st.session_state.glycan_features = glycan_features
            target_smiles = glycan_features.smiles

            if input_mode == "🤖 Auto Generate CDR3":
                # Step 1: CDR3 Candidate Generation
                st.write(f"🧬 Generating {n_candidates} CDR3 candidates (motif: {glycan_features.primary_motif})...")
                gen_config = GeneratorConfig(n_candidates=n_candidates)
                generator = CDR3CandidateGenerator(config=gen_config)
                raw_candidates = generator.generate(glycan_features)
                st.session_state.generated_candidates = raw_candidates

                # Step 2: Filtering
                st.write(f"🔬 Filtering {len(raw_candidates)} candidates...")
                filt_config = FilterConfig(
                    max_hydrophobicity=max_hydrophobicity if 'max_hydrophobicity' in dir() else 1.0,
                    check_liabilities=check_liabilities if 'check_liabilities' in dir() else True,
                )
                candidate_filter = CDR3CandidateFilter(config=filt_config)
                filtered = candidate_filter.filter(raw_candidates)
                st.session_state.filtered_candidates = filtered

                # Convert to DataFrame for existing pipeline
                candidates_df = pd.DataFrame({
                    "cdr3_seq": [c.sequence for c in filtered],
                    "candidate_id": [f"CAN_{i+1:03d}" for i in range(len(filtered))],
                    "source": [c.source for c in filtered],
                    "score_hint": [c.score_hint for c in filtered],
                })
                st.write(f"✅ {len(filtered)} candidates passed filter (from {len(raw_candidates)} generated)")
            else:
                # CSV mode
                candidates_df = parse_candidates_csv(uploaded_file)

            # Step 3: Existing Pipeline (Grafting → Docking → Scoring)
            st.write(f"⚗️ Running evaluation pipeline on {len(candidates_df)} candidates...")
            results_df = _run_batch_processing(target_smiles, candidates_df)
            results_df["is_pareto"] = _identify_pareto_front(results_df)

            # Merge source info if auto-generated
            if input_mode == "🤖 Auto Generate CDR3" and "source" in candidates_df.columns:
                results_df = results_df.merge(
                    candidates_df[["candidate_id", "source", "score_hint"]],
                    on="candidate_id", how="left",
                )

            st.session_state.results_df = results_df

            # Step 4: 3D Structure Generation
            st.write("🏗️ Building 3D structures...")
            _generate_3d_structures(results_df, target_smiles)

            status.update(label="✅ Analysis Complete!", state="complete")

        except Exception as e:
            st.session_state.error_message = str(e)
            status.update(label="❌ Analysis Failed", state="error")
        finally:
            st.session_state.running = False

if st.session_state.error_message:
    st.error(f"エラーが発生しました: {st.session_state.error_message}")


# ── Glycan Features Display ─────────────────────────────────────────
if st.session_state.glycan_features:
    gf = st.session_state.glycan_features
    with st.expander(f"🍬 Glycan Analysis: {gf.primary_motif}", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Monosaccharides", gf.n_monosaccharides)
        c2.metric("Branches", gf.n_branches)
        c3.metric("Charge", gf.total_charge)
        c4.metric("Motif", gf.primary_motif)

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Sialic Acid", "✓" if gf.has_sialic_acid else "✗")
        c6.metric("Fucose", "✓" if gf.has_fucose else "✗")
        c7.metric("Acetyl", "✓" if gf.has_acetyl else "✗")
        c8.metric("Hydroxyl Groups", gf.total_hydroxyl)


# ── Tabs ────────────────────────────────────────────────────────────
tab_analytics, tab_3d, tab_generation, tab_report = st.tabs(
    ["📊 Analytics", "🧬 3D Viewer", "🧪 CDR3 Generation", "📑 Report"]
)

df = st.session_state.results_df

# ── Tab 1: Analytics ────────────────────────────────────────────────
with tab_analytics:
    if df is None:
        st.info("👈 サイドバーからターゲット糖鎖を入力して解析を開始してください。")
    else:
        col_chart, col_table = st.columns([3, 2])
        with col_chart:
            st.subheader("Pareto Analysis")
            plot_df = df.dropna(subset=["calibrated_score", "hydrophobicity"])
            symbol_col = "source" if "source" in plot_df.columns else "is_pareto"
            fig = px.scatter(
                plot_df, x="calibrated_score", y="hydrophobicity",
                color="h_bonds", symbol=symbol_col,
                hover_data=["candidate_id", "cdr3_seq"],
                labels={"calibrated_score": "Calibrated Score (kcal/mol)",
                        "hydrophobicity": "Hydrophobicity", "h_bonds": "H-bonds"},
                color_continuous_scale="Viridis",
            )
            fig.update_layout(
                xaxis_title="Calibrated Score (lower = stronger)",
                yaxis_title="Hydrophobicity (lower = better)",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_table:
            st.subheader("Ranking Table")
            display_df = df.sort_values("calibrated_score").reset_index(drop=True)
            display_df.index += 1
            display_df.index.name = "Rank"
            show_cols = ["candidate_id", "cdr3_seq", "calibrated_score", "hydrophobicity", "h_bonds", "is_pareto"]
            if "source" in display_df.columns:
                show_cols.insert(3, "source")
            st.dataframe(
                display_df[show_cols].style.format(
                    {"calibrated_score": "{:.2f}", "hydrophobicity": "{:.1f}"}
                ),
                use_container_width=True,
            )

        st.divider()
        valid_df = df.dropna(subset=["calibrated_score"])
        pareto_count = df["is_pareto"].sum() if "is_pareto" in df.columns else 0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Candidates", len(df))
        m2.metric("Successful", len(valid_df))
        m3.metric("Pareto Optimal", int(pareto_count))
        m4.metric("Best Score", f"{valid_df['calibrated_score'].min():.2f}" if len(valid_df) > 0 else "N/A")


# ── Tab 2: 3D Viewer ───────────────────────────────────────────────
with tab_3d:
    if df is None:
        st.info("解析完了後に3D構造を表示できます。")
    else:
        selected_id = st.selectbox(
            "Select Candidate", options=df["candidate_id"].tolist(),
            format_func=lambda x: f"{x} — {df.loc[df['candidate_id'] == x, 'cdr3_seq'].values[0]}",
        )
        if selected_id:
            candidate_row = df[df["candidate_id"] == selected_id].iloc[0]
            col_info, col_view = st.columns([1, 3])
            with col_info:
                st.markdown(f"**Candidate:** {candidate_row['candidate_id']}")
                st.markdown(f"**CDR3:** `{candidate_row['cdr3_seq']}`")
                st.markdown(f"**Score:** {candidate_row['calibrated_score']:.2f} kcal/mol")
                st.markdown(f"**Hydrophobicity:** {candidate_row['hydrophobicity']:.1f}")
                st.markdown(f"**H-bonds:** {candidate_row['h_bonds']}")
                if "source" in candidate_row:
                    st.markdown(f"**Source:** {candidate_row.get('source', 'N/A')}")
                if candidate_row.get("is_pareto", False):
                    st.success("⭐ Pareto Optimal")
            with col_view:
                try:
                    render_3d_structure(selected_id, st.session_state.pdb_structures)
                except Exception:
                    st.warning("3D構造の表示にはPDB構造データが必要です。")


# ── Tab 3: CDR3 Generation Details ──────────────────────────────────
with tab_generation:
    gf = st.session_state.glycan_features
    gen_cands = st.session_state.generated_candidates
    filt_cands = st.session_state.filtered_candidates

    if gf is None:
        st.info("Auto Generateモードで解析を実行すると、CDR3生成の詳細が表示されます。")
    else:
        st.subheader("CDR3 Generation Pipeline")

        # Pipeline flow
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown("#### 1. Glycan Features")
            feature_data = gf.to_dict()
            st.json(feature_data)

        with col_b:
            st.markdown("#### 2. Generated Candidates")
            if gen_cands:
                source_counts = {}
                for c in gen_cands:
                    source_counts[c.source] = source_counts.get(c.source, 0) + 1
                st.metric("Total Generated", len(gen_cands))
                for source, count in source_counts.items():
                    st.caption(f"  {source}: {count}")

                gen_df = pd.DataFrame([{
                    "sequence": c.sequence, "source": c.source,
                    "aromatic%": f"{c.aromatic_ratio:.0%}",
                    "score_hint": c.score_hint,
                } for c in gen_cands[:20]])
                st.dataframe(gen_df, use_container_width=True, height=300)
            else:
                st.caption("CSVモードでは候補生成は行われません。")

        with col_c:
            st.markdown("#### 3. After Filtering")
            if filt_cands:
                st.metric("Passed Filter", len(filt_cands))
                if gen_cands:
                    st.metric("Pass Rate", f"{len(filt_cands)/len(gen_cands):.0%}")
                filt_df = pd.DataFrame([{
                    "sequence": c.sequence, "source": c.source,
                    "length": c.length,
                } for c in filt_cands[:20]])
                st.dataframe(filt_df, use_container_width=True, height=300)
            else:
                st.caption("フィルタリング結果がありません。")


# ── Tab 4: Report ───────────────────────────────────────────────────
with tab_report:
    if df is None:
        st.info("解析完了後にレポートを生成できます。")
    else:
        st.subheader("📄 Analysis Report")
        col_preview, col_download = st.columns([3, 1])

        with col_preview:
            st.markdown("### Summary")
            valid_df = df.dropna(subset=["calibrated_score"])
            pareto_df = df[df["is_pareto"]] if "is_pareto" in df.columns else pd.DataFrame()

            st.markdown(
                f"- **解析候補数:** {len(df)}\n"
                f"- **成功:** {len(valid_df)} / **失敗:** {len(df) - len(valid_df)}\n"
                f"- **パレート最適候補:** {len(pareto_df)}\n"
                f"- **最良スコア:** {valid_df['calibrated_score'].min():.2f} kcal/mol"
                if len(valid_df) > 0 else "有効な結果がありません。"
            )
            if len(pareto_df) > 0:
                st.markdown("### Pareto Optimal Candidates")
                st.dataframe(
                    pareto_df[["candidate_id", "cdr3_seq", "calibrated_score", "hydrophobicity", "h_bonds"]],
                    use_container_width=True,
                )

        with col_download:
            st.markdown("### Export")
            target_smiles = st.session_state.glycan_features.smiles if st.session_state.glycan_features else ""
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download CSV", data=csv_data,
                file_name="glycoantibody_results.csv", mime="text/csv", use_container_width=True)
            try:
                report = RankingReport(df, target_smiles=target_smiles)
                pdf_bytes = report.generate_pdf()
                st.download_button("📥 Download PDF Report", data=pdf_bytes,
                    file_name="glycoantibody_report.pdf", mime="application/pdf", use_container_width=True)
            except Exception as e:
                st.warning(f"PDF生成エラー: {e}")

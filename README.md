# GlycoAntibody Studio — Cloud

糖鎖抗原ターゲット抗体のCDR自動設計・シミュレーション解析を、インストール不要でブラウザから実行できるStreamlit Cloud対応軽量版。

> **クラウド実行版（軽量版）** — ブラウザだけで動作するデモ・プレゼンテーション向け版です。
> stmol / AutoDock Vina / OpenMM などStreamlit Cloud非対応の重量ライブラリを除去し、シミュレーションモードで全パイプラインを再現しています。
> ローカル実行フル版（実ドッキング計算対応）は [GlycoAntibodyStudio](https://github.com/TSUBAKI0531/GlycoAntibodyStudio) を参照してください。

---

## 解決した課題

癌関連糖鎖抗原（TACA）を標的とした抗体の計算設計は、CDR移植・構造最適化・ドッキング・候補選定を別々のツールで行う必要があった。本ツールは糖鎖のSMILESとCDR3候補リスト（CSV）を入力するだけで全工程をStreamlit UIで完結させる。さらにcloud版では**糖鎖特徴量からCDR3候補を自動生成する**パイプラインを追加し、CSVを用意せずともデモが実行できる。Streamlit Cloud上で動作するため、ウェットラボ研究者がローカル環境を用意せずにプレゼンテーションや初期スクリーニングに利用できる。

---

## 主要機能

> **注:** このcloud版はシミュレーションモードのみで動作します。実際のドッキング計算（AutoDock Vina）・構造最適化（OpenMM）は実行されません。

- **CDR3 Auto Generation** — 糖鎖のSMILES / GlyTouCan ID / IUPAC-condensedを入力するだけでモチーフベース・ルールベース・変異導入の3アプローチでCDR3候補を自動生成。
- **CDR3 Candidate Filtering** — 疎水性（GRAVY）・配列長・Liabilityモチーフ（脱アミド化・酸化感受性配列）によるフィルタリング。
- **Simulation Docking** — AutoDock Vina の代替として、芳香族・荷電アミノ酸の組成・CDR3長をバイアス項とした物理化学的シミュレーションスコアを返す（シード固定で再現性あり）。
- **Pareto Analysis** — 結合親和性（calibrated score）× 疎水性のトレードオフを多目的最適化で可視化。パレート最適候補を星マークでハイライト。
- **3D Viewer** — py3Dmol HTML埋め込みによるCDRループ構造の確認（stmol不使用）。
- **PDF / CSV Report** — サマリー・パレート図・ランキング表を含む自動レポートのダウンロード。

---

## 技術スタック

| カテゴリ | 使用技術 |
|---|---|
| 分子モデリング | BioPython（配列解析・疎水性/等電点計算）、シミュレーションスコアエンジン（RDKit不要） |
| 抗体工学 | ANARCI（IMGT番号付け、未インストール時は位置ベースフォールバック） |
| 可視化 | Plotly（パレート図）、py3Dmol HTML埋め込み（3D分子ビューア）、Matplotlib（PDF用チャート） |
| レポート出力 | fpdf2（PDFレポート、テキストフォールバックあり）、xlsxwriter（Excelエクスポート） |
| UI / データ | Streamlit（session_state管理・プログレスバー・タブレイアウト）、pandas / numpy |
| インフラ | **Streamlit Cloud 対応**（pip install のみ、conda / conda-forge 不要） |

---

## アーキテクチャ

```mermaid
graph TB
    subgraph UI["app.py — Streamlit UI"]
        SB[サイドバー<br/>糖鎖入力 / CDR3自動生成 or CSV]
        TAB1[📊 Analytics<br/>Pareto Analysis]
        TAB2[🧬 3D Viewer<br/>py3Dmol HTML埋め込み]
        TAB3[🧪 CDR3 Generation<br/>生成詳細ログ]
        TAB4[📑 Report<br/>CSV / PDF Export]
    end

    subgraph Core["modules/ — 解析エンジン"]
        GI["glycan_input.py<br/>糖鎖入力パーサー<br/>SMILES/GlyTouCan/IUPAC<br/>TACAモチーフ検出"]
        GEN["cdr3_generator.py<br/>CDR3CandidateGenerator<br/>モチーフ / ルール / 変異ベース"]
        FLT["candidate_filter.py<br/>CDR3CandidateFilter<br/>疎水性・Liability フィルタ"]
        ENG["engine.py<br/>GlycoEngine<br/>シミュレーションパイプライン<br/>EngineConfig"]
        RPT["reports.py<br/>RankingReport<br/>Pareto Chart / PDF"]
        VIS["visualization.py<br/>render_3d_structure()<br/>py3Dmol HTML埋め込み"]
        UTL["utils.py<br/>SMILES検証 / CDR注釈<br/>配列解析"]
        YM["your_modules.py<br/>ComplexBuilder（α-helix近似PDB）<br/>AntibodyGraftingEngine"]
    end

    SB --> GI
    GI --> GEN
    GEN --> FLT
    FLT --> ENG
    SB --> ENG
    TAB1 --> RPT
    TAB2 --> VIS
    TAB3 --> GEN
    TAB4 --> RPT
    ENG --> UTL
    ENG --> YM

    style UI fill:#E8F4FD,stroke:#2196F3
    style Core fill:#FFF3E0,stroke:#FF9800
```

### パイプラインフロー

```
【Auto Generateモード】
入力: 糖鎖 SMILES / GlyTouCan ID / IUPAC-condensed
  │
  ├─ Step 0: Glycan Feature Extraction ─ モノサッカライド組成・TACAモチーフ検出
  ├─ Step 1: CDR3 Generation ──────────── モチーフ/ルール/変異ベースで候補生成
  ├─ Step 2: Filtering ────────────────── 疎水性・Liabilityモチーフでフィルタ
  └─ Step 3–4: Simulation Pipeline ────── 下記 CSV モードと共通
  │
【CSVモード（従来フロー）】
入力: 糖鎖 SMILES + CDR3 候補リスト (CSV)
  │
  ├─ Step 1: CDR Grafting ──── トラスツズマブVH IMGT位置へのCDR3置換
  ├─ Step 2: Placeholder PDB ─ α-helix近似座標によるPDB生成
  ├─ Step 3: Simulation Score ─ 芳香族・荷電残基組成バイアス付きスコア
  └─ Step 4: Pareto Analysis ── calibrated score × 疎水性のトレードオフ
  │
出力: パレート最適候補 + 3D構造 + PDF レポート
```

### ファイル別役割

| ファイル | 役割 |
|---|---|
| `app.py` | UI・session_state管理・2入力モード・4タブレイアウト・Paretoフロント計算 |
| `modules/glycan_input.py` | 入力パース（SMILES/GlyTouCan/IUPAC）・`GlycanFeatures` dataclass・TACAモチーフ検出 |
| `modules/cdr3_generator.py` | `CDR3CandidateGenerator`・`CDR3Candidate`・`GeneratorConfig` |
| `modules/candidate_filter.py` | `CDR3CandidateFilter`・疎水性/Liability/長さフィルタ・`FilterConfig` |
| `modules/engine.py` | `GlycoEngine`（シミュレーション専用）・`EngineConfig`・`DockingResult`・`PipelineResult` |
| `modules/utils.py` | SMILES検証・CDR注釈（ANARCIフォールバック）・配列解析 |
| `modules/reports.py` | `RankingReport`（fpdf2 PDF→テキストフォールバック）・Paretoチャート |
| `modules/visualization.py` | `render_3d_structure()`（py3Dmol HTML埋め込み→プレースホルダー） |
| `your_modules.py` | `ComplexBuilder`（α-helix近似PDB）・`AntibodyGraftingEngine`・`CDRSet`・`GraftResult` |

---

## 使用方法

### Streamlit Cloudで実行

[こちらのリンクからブラウザで直接アクセスできます](https://glycoantibodystudio-cloud-mndqb3radukjr85wycyand.streamlit.app/)。インストール不要。

### ローカルで実行

```bash
# 1. リポジトリのクローン
git clone https://github.com/TSUBAKI0531/GlycoAntibodyStudio-cloud.git
cd GlycoAntibodyStudio-cloud

# 2. 依存ライブラリのインストール（pip のみ、conda 不要）
pip install -r requirements.txt

# 3. アプリの起動
streamlit run app.py
```

### デモ実行（2種類のモード）

**Auto Generateモード（CDR3自動生成）**
1. サイドバーで `🤖 Auto Generate CDR3` を選択
2. **Target Glycan** に糖鎖 SMILES / GlyTouCan ID / IUPAC-condensed を入力
   - 例（Tn抗原）: `OC[C@H]1OC(O)[C@@H](O)[C@@H](NC(C)=O)[C@@H]1O`
   - 例（GlyTouCan ID）: `G00051MO`
3. **Start Analysis** をクリック → 候補が自動生成されて解析が実行される

**CSVモード**
1. サイドバーで `📄 Upload CSV` を選択
2. 糖鎖 SMILES を入力
3. `cdr3_seq` 列を持つCSVをアップロード（付属の `sample_candidates.csv` で試せる）
4. **Start Analysis** をクリック

### 結果の確認

- **Analytics** タブ — Pareto図とランキングテーブル
- **3D Viewer** タブ — 個別候補の構造確認
- **CDR3 Generation** タブ — 自動生成モード時の生成ログ・フィルタ結果
- **Report** タブ — CSV / PDFレポートのダウンロード

---

## 設計上の工夫

**stmol除去とpy3Dmol HTML埋め込みへの置き換え**
Streamlit CloudはstmolパッケージのWebGL依存をサポートしないため、3D表示を`st.components.v1.html()`を用いたpy3Dmol HTML埋め込みに切り替えた。クラウド制約への対応として、インタラクティブ性を維持しながら依存を削減している。

**AutoDock Vina除去とシミュレーションモード採用**
AutoDock Vinaはバイナリ実行ファイルのインストールを必要とするため、Streamlit Cloudでは使用できない。そのため`GlycoEngine._simulate_docking()`が芳香族・荷電アミノ酸の組成とCDR3長をバイアス項とした物理化学的シミュレーションスコアを返す。`random_seed`固定により再現性を担保しており、デモ・プレゼンテーション用途に適している。

**OpenMM除去とプレースホルダーPDB**
OpenMM / PDBFixerはcondaでのインストールを必要とするため除去。`ComplexBuilder`がα-helix近似座標によるプレースホルダーPDBを生成し、3Dビューアの動作確認を可能にしている。

**段階的フォールバック（Cloud制約への適応）**
重量依存ライブラリの欠如をすべて`try/except ImportError`で吸収するフォールバック設計はフル版から継承しつつ、cloud版では「フォールバック先が常用パス」となるよう設計している。

```
3D表示:    stmol → py3Dmol HTML埋め込み（cloud版の常用パス） → テキスト
構造構築:  OpenMM + PDBFixer → α-helix近似PDB（cloud版の常用パス）
ドッキング: AutoDock Vina → シミュレーションスコア（cloud版の常用パス）
CDR注釈:   ANARCI → 位置ベースフォールバック（cloud版の常用パス）
```

**純粋解析エンジンの分離**
`GlycoEngine`はStreamlitを一切importしないため、CLI実行やユニットテストが可能な構造を維持している。

---

## 2系統管理について（フル版 vs クラウド版）

本リポジトリはStreamlit Cloud対応の軽量版です。stmol・AutoDock Vina・OpenMM などStreamlit Cloud非対応の重量ライブラリを除去し、cloud版独自のCDR3自動生成パイプラインを追加しています。

| | [GlycoAntibodyStudio](https://github.com/TSUBAKI0531/GlycoAntibodyStudio)（フル版） | このリポジトリ（クラウド版） |
|---|---|---|
| 実行環境 | ローカル / WSL | Streamlit Cloud / ローカル |
| ドッキング | AutoDock Vina（実計算）/ シミュレーション | シミュレーションのみ |
| 3D表示 | stmol（インタラクティブ） | py3Dmol HTML埋め込み |
| 構造最適化 | OpenMM AMBER14 | プレースホルダー |
| CDR3生成 | CSVアップロードのみ | Auto Generate + CSVアップロード |
| 用途 | 研究・本番解析 | デモ・プレゼンテーション・初期スクリーニング |

---

## 今後の拡張可能性

- **深層学習CDR生成の統合** — AbLang / IgFold を `CDR3CandidateGenerator` のバックエンドとして接続し、モチーフベース生成から機械学習ベース予測へ移行（インタフェースは設計済み）
- **GlyTouCan API連携** — GlyTouCan IDからSMILESをリアルタイム取得する機能の追加
- **より高精度なシミュレーションスコア** — 候補絞り込み後にフル版へのエスカレーション（クラウド→ローカルの2段階スクリーニングワークフロー）

---

## ライセンス

MIT License

---

## Author

GitHub: [@TSUBAKI0531](https://github.com/TSUBAKI0531)

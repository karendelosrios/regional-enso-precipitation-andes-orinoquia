"""Build curated supplementary material for Article 1.

The supplement is organized around the main paper decisions:
classification, extremes, detailed CHIRPS-IDEAM validation, full SHAP panels,
MJO, spatial/topographic diagnostics, nonstationarity, and causal diagnostics
remain outside the main article. This script copies a curated set of files and
writes Markdown/LaTeX inventories for submission and MDPI template integration.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import BASE_DIR, FIGURES_DIR, TABLES_DIR

ADV_FIG = FIGURES_DIR / "advanced"
RESID_FIG = FIGURES_DIR / "residuals"
WALK_FIG = FIGURES_DIR / "walkforward_all"
ADV_TAB = TABLES_DIR / "advanced"

SUBMISSION_SUPP = BASE_DIR / "submission_kit" / "supplement"
LATEX_SUPP = BASE_DIR / "hidrologia_paper_v2" / "supplementary_material"
LATEX_FIGS = LATEX_SUPP / "supplementary_figures"
LATEX_TABLES = LATEX_SUPP / "supplementary_tables"
DOCS = BASE_DIR / "docs"


@dataclass(frozen=True)
class SupplementFile:
    section: str
    label: str
    source: Path
    caption: str


FIGURES = [
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Figure S1",
        ADV_FIG / "fig49_chirps_ideam_station_anomaly_composite.png",
        "Regional monthly IDEAM station anomalies compared with CHIRPS anomalies for Andes and Orinoquia.",
    ),
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Figure S2",
        ADV_FIG / "fig46_chirps_ideam_station_validation_summary.png",
        "Station-pixel CHIRPS-IDEAM validation summary by region.",
    ),
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Figure S3",
        ADV_FIG / "fig47_chirps_ideam_monthly_validation_heatmap_compact.png",
        "Monthly CHIRPS-IDEAM validation heatmap used to evaluate seasonal consistency.",
    ),
    SupplementFile(
        "S2. Seasonality and robust lag details",
        "Figure S4",
        ADV_FIG / "fig32_regional_seasonality_climatology.png",
        "Regional monthly climatology and season definitions for Andes and Orinoquia.",
    ),
    SupplementFile(
        "S2. Seasonality and robust lag details",
        "Figure S5",
        ADV_FIG / "robust_lag_correlation_ci.png",
        "Annual ONI lag correlations with block-bootstrap confidence intervals.",
    ),
    SupplementFile(
        "S3. Temporal validation and residual diagnostics",
        "Figure S6",
        ADV_FIG / "nested_temporal_skill_summary.png",
        "Nested/rolling temporal skill summary for regional models.",
    ),
    SupplementFile(
        "S3. Temporal validation and residual diagnostics",
        "Figure S7",
        RESID_FIG / "residual_diagnostics_andes.png",
        "Residual diagnostics for Andes regional predictive models.",
    ),
    SupplementFile(
        "S3. Temporal validation and residual diagnostics",
        "Figure S8",
        RESID_FIG / "residual_diagnostics_orinoquia.png",
        "Residual diagnostics for Orinoquia regional predictive models.",
    ),
    SupplementFile(
        "S4. Classification and extremes",
        "Figure S9",
        ADV_FIG / "fig34_classification_metrics.png",
        "Dry/normal/wet classification metrics retained as supplementary evidence.",
    ),
    SupplementFile(
        "S4. Classification and extremes",
        "Figure S10",
        ADV_FIG / "fig34_per_class_recall.png",
        "Per-class recall for dry, normal, and wet categories.",
    ),
    SupplementFile(
        "S5. Interpretability details",
        "Figure S11",
        ADV_FIG / "shap_Ridge_Andes_MultiIndex_summary.png",
        "Ridge multi-index SHAP-style summary for Andes.",
    ),
    SupplementFile(
        "S5. Interpretability details",
        "Figure S12",
        ADV_FIG / "shap_Ridge_Orinoquia_MultiIndex_summary.png",
        "Ridge multi-index SHAP-style summary for Orinoquia.",
    ),
    SupplementFile(
        "S6. MJO exploratory analysis",
        "Figure S13",
        ADV_FIG / "figS22_mjo_activity_precip_anomalies.png",
        "Exploratory MJO activity and regional precipitation anomaly associations.",
    ),
    SupplementFile(
        "S6. MJO exploratory analysis",
        "Figure S14",
        ADV_FIG / "figS23_mjo_phase_by_region.png",
        "Exploratory MJO phase summaries by region.",
    ),
    SupplementFile(
        "S7. Spatial/topographic transition to Article 2",
        "Figure S15",
        ADV_FIG / "figS3_spatial_sensitivity.png",
        "Spatial ENSO sensitivity diagnostic retained as context for the second article.",
    ),
    SupplementFile(
        "S7. Spatial/topographic transition to Article 2",
        "Figure S16",
        ADV_FIG / "figS7_spatial_topography_model_importance.png",
        "Topographic model importance retained as exploratory context for Article 2.",
    ),
]

TABLES = [
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Table S1",
        ADV_TAB / "chirps_ideam_station_validation_by_region.csv",
        "Station-pixel CHIRPS-IDEAM validation summary by region.",
    ),
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Table S2",
        ADV_TAB / "chirps_ideam_station_validation_by_region_season.csv",
        "Station-pixel CHIRPS-IDEAM validation summary by region and season.",
    ),
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Table S3",
        ADV_TAB / "chirps_ideam_station_validation_by_station.csv",
        "Full station-level CHIRPS-IDEAM validation metrics.",
    ),
    SupplementFile(
        "S1. CHIRPS-IDEAM comparison",
        "Table S4",
        ADV_TAB / "chirps_ideam_gridded_comparison_summary.csv",
        "CHIRPS comparison with the IDEAM-associated gridded reference.",
    ),
    SupplementFile(
        "S2. Seasonality and robust lag details",
        "Table S5",
        ADV_TAB / "robust_lag_correlations.csv",
        "Complete robust ONI and climate-index lag correlations with effective sample size and bootstrap intervals.",
    ),
    SupplementFile(
        "S2. Seasonality and robust lag details",
        "Table S6",
        ADV_TAB / "fdr_hypothesis_families.csv",
        "False-discovery-rate hypothesis families used in robust lag inference.",
    ),
    SupplementFile(
        "S3. Temporal validation and residual diagnostics",
        "Table S7",
        ADV_TAB / "rolling_window_model_performance.csv",
        "Rolling/expanding temporal validation performance.",
    ),
    SupplementFile(
        "S3. Temporal validation and residual diagnostics",
        "Table S8",
        ADV_TAB / "block_cv_performance.csv",
        "Block cross-validation performance for temporal robustness.",
    ),
    SupplementFile(
        "S3. Temporal validation and residual diagnostics",
        "Table S9",
        ADV_TAB / "residual_formal_diagnostics.csv",
        "Formal residual diagnostics for regional models.",
    ),
    SupplementFile(
        "S4. Classification and extremes",
        "Table S10",
        ADV_TAB / "hydroclimate_classification_metrics.csv",
        "Dry/normal/wet classification metrics retained as supplementary analysis.",
    ),
    SupplementFile(
        "S4. Classification and extremes",
        "Table S11",
        ADV_TAB / "extreme_event_model_metrics.csv",
        "Supplementary dry and wet extreme-event model metrics.",
    ),
    SupplementFile(
        "S5. Interpretability details",
        "Table S12",
        ADV_TAB / "shap_multi_index_all_results.csv",
        "Full multi-index interpretability and SHAP-style model results.",
    ),
    SupplementFile(
        "S5. Interpretability details",
        "Table S13",
        ADV_TAB / "shap_walkforward_comparison.csv",
        "Walk-forward interpretability comparison by model and region.",
    ),
    SupplementFile(
        "S6. MJO exploratory analysis",
        "Table S14",
        ADV_TAB / "mjo_exploratory_correlations.csv",
        "Exploratory MJO correlations with regional precipitation anomalies.",
    ),
    SupplementFile(
        "S6. MJO exploratory analysis",
        "Table S15",
        ADV_TAB / "mjo_phase_precip_anomaly_summary.csv",
        "Exploratory precipitation anomaly summaries by MJO phase.",
    ),
    SupplementFile(
        "S7. Spatial/topographic transition to Article 2",
        "Table S16",
        ADV_TAB / "spatial_topography_model_performance.csv",
        "Spatial/topographic model performance retained as Article 2 context.",
    ),
    SupplementFile(
        "S7. Spatial/topographic transition to Article 2",
        "Table S17",
        ADV_TAB / "spatial_topography_importance.csv",
        "Spatial/topographic predictor importance retained as Article 2 context.",
    ),
    SupplementFile(
        "S8. Nonstationarity and causal diagnostics",
        "Table S18",
        ADV_TAB / "changepoint_pelt_results.csv",
        "Exploratory changepoint diagnostics.",
    ),
    SupplementFile(
        "S8. Nonstationarity and causal diagnostics",
        "Table S19",
        ADV_TAB / "granger_causality_results.csv",
        "Exploratory Granger-style causality diagnostics; not used for causal claims.",
    ),
    SupplementFile(
        "S8. Nonstationarity and causal diagnostics",
        "Table S20",
        ADV_TAB / "ccm_results.csv",
        "Exploratory convergent-cross-mapping diagnostics; not used for causal claims.",
    ),
]


def clean_dir(path: Path, pattern: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.glob(pattern):
        if item.is_file():
            item.unlink()


def copy_file(item: SupplementFile, dst_dir: Path, prefix: str) -> Path | None:
    if not item.source.exists():
        return None
    dst_name = f"{prefix}_{item.source.name}"
    dst = dst_dir / dst_name
    shutil.copy2(item.source, dst)
    return dst


def preview_table(path: Path, n_rows: int = 6) -> str:
    if not path.exists():
        return "File not available."
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive for odd CSVs
        return f"Preview unavailable: {exc}"
    if df.empty:
        return "Empty table."
    view = df.head(n_rows).copy()
    max_cols = 8
    if len(view.columns) > max_cols:
        view = view.iloc[:, :max_cols]
    cols = [str(col) for col in view.columns]
    rows = []
    for _, row in view.iterrows():
        rows.append([str(row[col])[:80] for col in view.columns])
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(values) + " |" for values in rows]
    note = ""
    if len(df.columns) > max_cols:
        note = f"\n\nPreview limited to first {max_cols} columns of {len(df.columns)}."
    return "\n".join([header, sep] + body) + note


def build_inventory(copied_figs: list[tuple[SupplementFile, Path]], copied_tabs: list[tuple[SupplementFile, Path]]) -> str:
    lines = [
        "# Article 1 Supplementary Materials",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "This supplement contains supporting analyses for the regional ENSO-precipitation sensitivity paper. The main article retains Andes vs Orinoquia sensitivity, CHIRPS-IDEAM comparison, robust ONI lag inference, temporally validated interpretable models, and compact interpretability summaries. Classification, extremes, detailed station tables, full SHAP panels, MJO, spatial/topographic analyses, changepoints, and causal diagnostics are kept here as supplementary or exploratory evidence.",
        "",
        "Important language constraint: CHIRPS-IDEAM results are described as comparison/evaluation, not strict independent validation unless independence from CHIRPS/GPCC calibration sources is documented.",
        "",
    ]
    sections = []
    for item in list(FIGURES) + list(TABLES):
        if item.section not in sections:
            sections.append(item.section)

    fig_by_label = {item.label: (item, dst) for item, dst in copied_figs}
    tab_by_label = {item.label: (item, dst) for item, dst in copied_tabs}

    for section in sections:
        lines += [f"## {section}", ""]
        for item, dst in copied_figs:
            if item.section == section:
                lines += [
                    f"**{item.label}.** {item.caption}",
                    f"File: `{dst.name}`",
                    "",
                ]
        for item, dst in copied_tabs:
            if item.section == section:
                lines += [
                    f"**{item.label}.** {item.caption}",
                    f"File: `{dst.name}`",
                    "",
                    "Preview:",
                    "",
                    preview_table(dst),
                    "",
                ]

    missing = [
        item for item in list(FIGURES) + list(TABLES)
        if not item.source.exists()
    ]
    if missing:
        lines += ["## Missing Expected Files", ""]
        for item in missing:
            lines.append(f"- {item.label}: `{item.source}`")
        lines.append("")

    lines += [
        "## LaTeX Integration Note",
        "",
        "The MDPI template is located at `hidrologia_paper_v2/manuscript/enso_colombia_paper_hidrologia.tex`. The final manuscript should be migrated after the main text and supplement are locked, replacing older figure/table references with the seven-figure and five-table set selected for Article 1.",
        "",
    ]
    return "\n".join(lines)


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def build_latex(copied_figs: list[tuple[SupplementFile, Path]], copied_tabs: list[tuple[SupplementFile, Path]]) -> str:
    lines = [
        r"\section*{Supplementary Materials}",
        "",
        "This supplementary material supports the Article 1 analysis. CHIRPS-IDEAM results are treated as comparison/evaluation, not strict independent validation unless station independence from CHIRPS/GPCC calibration sources is documented.",
        "",
    ]
    sections = []
    for item in list(FIGURES) + list(TABLES):
        if item.section not in sections:
            sections.append(item.section)

    for section in sections:
        lines += [f"\\subsection*{{{latex_escape(section)}}}", ""]
        for item, dst in copied_figs:
            if item.section == section:
                rel = f"supplementary_figures/{dst.name}"
                lines += [
                    r"\begin{figure}[H]",
                    r"\centering",
                    f"\\includegraphics[width=0.95\\textwidth]{{{rel}}}",
                    f"\\caption*{{{latex_escape(item.label + '. ' + item.caption)}}}",
                    r"\end{figure}",
                    "",
                ]
        for item, dst in copied_tabs:
            if item.section == section:
                rel = f"supplementary_tables/{dst.name}"
                lines += [
                    f"\\noindent\\textbf{{{latex_escape(item.label)}.}} {latex_escape(item.caption)}\\\\",
                    f"Supplementary data file: \\texttt{{{latex_escape(rel)}}}.",
                    "",
                ]
    return "\n".join(lines)


def main() -> None:
    SUBMISSION_SUPP.mkdir(parents=True, exist_ok=True)
    LATEX_SUPP.mkdir(parents=True, exist_ok=True)
    clean_dir(LATEX_FIGS, "Figure_S*")
    clean_dir(LATEX_TABLES, "Table_S*")
    clean_dir(SUBMISSION_SUPP, "Figure_S*")
    clean_dir(SUBMISSION_SUPP, "Table_S*")

    copied_figs = []
    for item in FIGURES:
        label = item.label.replace(" ", "_")
        sub_dst = copy_file(item, SUBMISSION_SUPP, label)
        latex_dst = copy_file(item, LATEX_FIGS, label)
        if sub_dst and latex_dst:
            copied_figs.append((item, latex_dst))

    copied_tabs = []
    for item in TABLES:
        label = item.label.replace(" ", "_")
        sub_dst = copy_file(item, SUBMISSION_SUPP, label)
        latex_dst = copy_file(item, LATEX_TABLES, label)
        if sub_dst and latex_dst:
            copied_tabs.append((item, latex_dst))

    inventory = build_inventory(copied_figs, copied_tabs)
    latex = build_latex(copied_figs, copied_tabs)

    for path in [
        DOCS / "ARTICLE1_SUPPLEMENTARY_MATERIALS.md",
        SUBMISSION_SUPP / "article1_supplementary_materials.md",
        LATEX_SUPP / "supplementary_materials_inventory.md",
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inventory, encoding="utf-8")

    tex_path = LATEX_SUPP / "article1_supplementary_materials.tex"
    tex_path.write_text(latex, encoding="utf-8")

    bridge_path = DOCS / "ARTICLE1_LATEX_TEMPLATE_INTEGRATION.md"
    bridge_path.write_text(
        "\n".join(
            [
                "# Article 1 LaTeX Template Integration",
                "",
                "Target template:",
                "",
                "`hidrologia_paper_v2/manuscript/enso_colombia_paper_hidrologia.tex`",
                "",
                "Current status:",
                "",
                "- The MDPI template exists and includes older text, figures, and metrics.",
                "- The updated manuscript draft is in `docs/ARTICLE1_MANUSCRIPT_DRAFT.md`.",
                "- The updated supplement is in `hidrologia_paper_v2/supplementary_material/article1_supplementary_materials.tex`.",
                "- Final LaTeX migration should replace the older manuscript body after the supplement and main figure/table set are locked.",
                "",
                "Required migration rules:",
                "",
                "1. Use the updated title/question centered on regional hydroclimatic sensitivity and interpretable ENSO-precipitation relationships.",
                "2. Keep the main article to 7 figures and 5 tables.",
                "3. Replace old CHIRPS wording with comparison/evaluation language, not strict independent validation.",
                "4. Replace old lag-correlation values with robust ONI lag values from `table3_robust_oni_lag_sensitivity.csv`.",
                "5. Replace old model values with temporal validation values from `table4_temporal_validation_summary.csv`.",
                "6. Keep classification, extremes, MJO, spatial topography, causal diagnostics, and changepoints in the supplement.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("=" * 72)
    print("ARTICLE 1 SUPPLEMENTARY MATERIAL BUILT")
    print("=" * 72)
    print(f"Figures copied: {len(copied_figs)}")
    print(f"Tables copied: {len(copied_tabs)}")
    print(f"Markdown: {DOCS / 'ARTICLE1_SUPPLEMENTARY_MATERIALS.md'}")
    print(f"LaTeX supplement: {tex_path}")
    print(f"LaTeX bridge: {bridge_path}")


if __name__ == "__main__":
    main()

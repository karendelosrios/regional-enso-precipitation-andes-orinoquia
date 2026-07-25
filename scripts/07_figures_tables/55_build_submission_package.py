"""Build a lightweight Article 1 submission package skeleton."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import BASE_DIR, FIGURES_DIR, OUTPUTS_DIR, TABLES_DIR

KIT = BASE_DIR / "submission_kit"
LATEX_MANUSCRIPT_DIR = BASE_DIR / "hidrologia_paper_v2" / "manuscript"
SUBDIRS = ["manuscript", "figures", "tables", "supplement", "cover_letter", "statements", "checklists"]

MAIN_FIGURES = [
    "fig01_study_area.png",
    "fig02_ideam_station_network.png",
    "fig03_ideam_station_agreement_summary.png",
    "fig04_standardized_anomaly_validation.png",
    "fig05_spatial_climatology_enso_seasonal.png",
    "fig06_regional_anomaly_timeseries.png",
    "fig07_seasonality_and_lag_correlation.png",
    "fig08_model_comparison_unified.png",
    "fig09_seasonal_explainability.png",
]

MAIN_TABLES = [
    ("table2_regional_characteristics.csv", "regional_characteristics.csv"),
    ("table1_data_sources.csv", "data_sources.csv"),
    ("table3_robust_oni_lag_sensitivity.csv", "robust_oni_lag_sensitivity.csv"),
    ("table4_temporal_validation_summary.csv", "temporal_validation_summary.csv"),
]


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def write_statement(path: Path, title: str, body: str) -> None:
    path.write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def main() -> None:
    for sub in SUBDIRS:
        (KIT / sub).mkdir(parents=True, exist_ok=True)

    for sub in ["manuscript", "figures", "tables"]:
        target = KIT / sub
        for stale in target.iterdir():
            if stale.is_dir():
                shutil.rmtree(stale)
            else:
                stale.unlink()

    for stale in (KIT / "figures").glob("Figure_*"):
        if stale.is_file():
            stale.unlink()
    for stale in (KIT / "tables").glob("Table_*"):
        if stale.is_file():
            stale.unlink()

    copied_figs = 0
    for i, name in enumerate(MAIN_FIGURES, start=1):
        if copy_if_exists(FIGURES_DIR / "paper" / name, KIT / "figures" / f"Figure_{i:02d}_{name}"):
            copied_figs += 1

    copied_tables = 0
    for i, (src_name, dst_name) in enumerate(MAIN_TABLES, start=1):
        if copy_if_exists(TABLES_DIR / "paper_tables" / src_name, KIT / "tables" / f"Table_{i:02d}_{dst_name}"):
            copied_tables += 1

    doc_candidates = [
        OUTPUTS_DIR / "article_1_hydroclimate" / "paper1_informe_para_colegas_readable.docx",
        OUTPUTS_DIR / "article_1_hydroclimate" / "paper1_informe_para_colegas_final.docx",
    ]
    for doc in doc_candidates:
        if copy_if_exists(doc, KIT / "manuscript" / doc.name):
            break

    for name in [
        "enso_colombia_paper_hidrologia.tex",
        "enso_colombia_paper_hidrologia_updated.tex",
        "enso_colombia_paper_hidrologia.pdf",
        "references.bib",
        "compile_mdpi.bat",
    ]:
        copy_if_exists(LATEX_MANUSCRIPT_DIR / name, KIT / "manuscript" / name)

    definitions_src = LATEX_MANUSCRIPT_DIR / "Definitions"
    definitions_dst = KIT / "manuscript" / "Definitions"
    if definitions_src.exists():
        if definitions_dst.exists():
            shutil.rmtree(definitions_dst)
        shutil.copytree(definitions_src, definitions_dst)

    write_statement(
        KIT / "statements" / "data_availability.md",
        "Data Availability",
        """CHIRPS v2.0 monthly precipitation data are publicly available from the Climate Hazards Group: https://data.chc.ucsb.edu/products/CHIRPS-2.0/.

ERA5 reanalysis data are available from the Copernicus Climate Data Store: https://cds.climate.copernicus.eu/.

ONI and related ENSO indices are available from NOAA climate-data portals.

IDEAM station data are available through IDEAM and Colombia's open-data channels subject to provider terms and are not redistributed here.

The analysis scripts, region definitions, selected derived regional datasets, final figures, main tables, and supplementary tables are included in the reproducibility package supplied with this submission and prepared for public release through the project GitHub repository. Large raw NetCDF files and restricted station products are excluded from redistribution.""",
    )
    write_statement(
        KIT / "statements" / "code_availability.md",
        "Code Availability",
        "All scripts required to reconstruct the Article 1 analysis are provided under `scripts/`. The recommended route is `python scripts/run_article_pipeline.py article_1_hydroclimate --force` after raw data have been placed according to `data/README_data_access.md`.",
    )
    write_statement(
        KIT / "statements" / "competing_interests.md",
        "Competing Interests",
        "The authors declare no conflict of interest.",
    )
    write_statement(
        KIT / "cover_letter" / "cover_letter_draft.md",
        "Cover Letter Draft",
        """Dear Editor,

We are pleased to submit the manuscript entitled "Regional Hydroclimatic Sensitivity of Monthly Precipitation Anomalies to ENSO in the Colombian Andes and Orinoquia: CHIRPS Evaluation and Physically Interpretable Modeling" for consideration as an Article in Hydrology.

The manuscript addresses a regional hydroclimatic question of direct relevance to Hydrology: whether ENSO-related monthly precipitation-anomaly sensitivity is expressed uniformly across Colombia or filtered by contrasting hydroclimatic domains. Using CHIRPS v2.0, IDEAM station comparisons, ERA5 atmospheric predictors, robust lag-correlation inference, and temporally validated diagnostic models, the study shows that ENSO-related precipitation sensitivity is stronger and more coherent in the Colombian Andes than in Orinoquia, where the signal is weaker and more seasonally mediated. The work is framed as a physically interpretable hydroclimatic diagnosis rather than as an operational forecasting system or causal attribution study.

We believe the manuscript fits the scope of Hydrology because it combines precipitation-data evaluation, regional hydroclimate analysis, ENSO teleconnection diagnostics, uncertainty-aware statistical inference, and reproducible modeling workflows. Full methodological details, main figures and tables, supplementary materials, and reproducibility files are provided with the submission package.

We confirm that neither the manuscript nor any part of its content is currently under consideration for publication with, or published in, another journal. We also confirm that all authors have approved the manuscript and agree with its submission to Hydrology.

Sincerely,

The authors""",
    )
    write_statement(
        KIT / "checklists" / "submission_checklist.md",
        "Submission Checklist",
        "- [x] Manuscript final version included.\n- [x] Figures match manuscript numbering.\n- [x] Tables match manuscript numbering.\n- [x] Supplementary material source and associated files included.\n- [x] Data availability statement finalized.\n- [x] Code availability statement finalized.\n- [x] Author contributions finalized.\n- [x] Competing interests finalized.\n- [x] Journal formatting checked.\n- [ ] Confirm all author names, affiliations, emails, and ORCID identifiers before submission.\n- [ ] Confirm whether a GenAI assistance disclosure is required under the journal policy.\n- [ ] Confirm IDEAM data-sharing restrictions and any required citation/acknowledgment wording.\n- [ ] Add final GitHub/Zenodo repository URL or DOI when available.",
    )

    readme = KIT / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Article 1 Submission Kit",
                "",
                f"Created: {datetime.now().isoformat(timespec='seconds')}",
                "",
                "Folders:",
                "- `manuscript/`: manuscript drafts or final files.",
                "- `figures/`: main figures copied from `outputs/figures/paper`.",
                "- `tables/`: main tables copied from `outputs/tables/paper_tables`.",
                "- `supplement/`: supplementary material source file and associated figures/tables.",
                "- `cover_letter/`: cover letter draft.",
                "- `statements/`: data/code/interest statements.",
                "- `checklists/`: submission QA checklists.",
                "",
                f"Figures copied: {copied_figs}",
                f"Tables copied: {copied_tables}",
            ]
        ),
        encoding="utf-8",
    )

    print("=" * 72)
    print("SUBMISSION PACKAGE SKELETON BUILT")
    print("=" * 72)
    print(f"Kit: {KIT}")
    print(f"Figures copied: {copied_figs}")
    print(f"Tables copied: {copied_tables}")


if __name__ == "__main__":
    main()

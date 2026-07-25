"""Prepare a clean GitHub reproduction package for Article 1.

The package intentionally excludes large or restricted raw data. It includes
the scripts, final paper outputs, supplementary material, selected lightweight
derived datasets, and documentation needed to reconstruct the analysis when
external raw data are placed in the expected folders.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import BASE_DIR, DATA_PROCESSED, DATA_RAW, FIGURES_DIR, TABLES_DIR

TARGET = BASE_DIR / "hidrologia_paper_v2" / "github_repository_material"
FINAL_TARGET = BASE_DIR / "hidrologia_paper_v2" / "final_submission_package" / "github_repository_material"

SCRIPT_NAMES = [
    "config.py",
    "run_pipeline.py",
    "run_article_pipeline.py",
    "article_pipeline_config.py",
    "02_define_regions.py",
    "03_compute_climatology_anomaly.py",
    "04_integrate_oni_lags.py",
    "08_integrate_era5.py",
    "08b_recompute_humidity_buck.py",
    "09_diagnostic_analysis.py",
    "12_compare_ideam.py",
    "14_train_refined.py",
    "22_download_enso_diversity.py",
    "26_residual_analysis.py",
    "28_integrate_climate_indices.py",
    "29_model_comparison_oni_vs_multiindex.py",
    "31_shap_multi_index_analysis.py",
    "32_regional_seasonality_analysis.py",
    "34_hydroclimate_classification_confusion.py",
    "35_chirps_ideam_validation_metrics.py",
    "38_block_cv_temporal.py",
    "41_model_comparison_tests.py",
    "45_formal_residual_diagnostics.py",
    "46_validate_chirps_against_ideam_stations.py",
    "47_download_clean_ideam_stations.py",
    "47_chirps_ideam_monthly_validation_heatmap.py",
    "47b_chirps_ideam_monthly_validation_matrix.py",
    "47c_chirps_ideam_monthly_validation_matrix_4metrics.py",
    "48_mjo_exploratory_supplement.py",
    "49_station_chirps_anomaly_composite.py",
    "50_spatial_climatology_anomaly_maps.py",
    "52_prepare_article1_reanalysis.py",
    "53_robust_correlation_inference.py",
    "54_nested_temporal_validation.py",
    "55_build_submission_package.py",
    "56_refine_geography_figures.py",
    "57_build_final_article_assets.py",
    "58_build_supplementary_material.py",
    "59_prepare_github_repository_material.py",
    "60_build_mdpi_latex_manuscript.py",
    "62_build_article1_requested_main_figures.py",
    "63_build_article1_seasonal_explainability.py",
    "99_generate_all_paper_figures.py",
]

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
    "table1_data_sources.csv",
    "table2_regional_characteristics.csv",
    "table3_robust_oni_lag_sensitivity.csv",
    "table4_temporal_validation_summary.csv",
]

DERIVED_DATASETS = [
    "dataset_monthly_integrated.csv",
    "dataset_monthly_integrated.nc",
    "regional_anomalies.csv",
    "regional_anomalies.nc",
    "enso_diversity_indices.csv",
    "mjo_monthly_exploratory.csv",
    "department_correlations.csv",
    "topography_andes.csv",
    "topography_orinoquia.csv",
]

DOCS = [
    "REANALYSIS_ARTICLE1_SPEC.md",
    "ARTICLE1_EVIDENCE_MATRIX.md",
    "ARTICLE1_MAIN_SUPPLEMENT_DECISIONS.md",
    "ARTICLE1_METHOD_ALIGNMENT_AUDIT.md",
    "ARTICLE1_FINAL_FIGURES_TABLES_CAPTIONS.md",
    "ARTICLE1_SUPPLEMENTARY_MATERIALS.md",
    "ARTICLE1_LATEX_TEMPLATE_INTEGRATION.md",
]


def ensure_under(path: Path, root: Path) -> None:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if root_resolved not in resolved.parents and resolved != root_resolved:
        raise RuntimeError(f"Refusing to modify path outside target root: {resolved}")


def clean_target(target: Path) -> None:
    ensure_under(target, BASE_DIR / "hidrologia_paper_v2")
    target.mkdir(parents=True, exist_ok=True)
    for name in ["scripts", "docs", "data", "outputs"]:
        path = target / name
        ensure_under(path, target)
        if path.exists():
            shutil.rmtree(path)
    for name in ["README.md", "data_availability.md", "reproducibility_workflow.md", "CITATION.cff", "LICENSE.md", "MANIFEST.csv", ".gitignore", "requirements.txt"]:
        path = target / name
        ensure_under(path, target)
        if path.exists():
            path.unlink()


def copy_if_exists(src: Path, dst: Path, records: list[dict], role: str) -> bool:
    if not src.exists():
        records.append({"role": role, "source": str(src), "destination": str(dst), "status": "missing", "bytes": "", "sha256": ""})
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    records.append(
        {
            "role": role,
            "source": str(src.relative_to(BASE_DIR) if src.is_relative_to(BASE_DIR) else src),
            "destination": str(dst.relative_to(TARGET) if TARGET in dst.resolve().parents else dst),
            "status": "copied",
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }
    )
    return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text(path: Path, text: str, records: list[dict], role: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    records.append({"role": role, "source": "generated", "destination": str(path.relative_to(TARGET)), "status": "generated", "bytes": path.stat().st_size, "sha256": sha256_file(path)})


def build_readme() -> str:
    return """# Regional Hydroclimatic ENSO-Precipitation Sensitivity in the Colombian Andes and Orinoquia

This repository contains the reproducible material for Article 1 of the ENSO-Colombia project:

**Regional hydroclimatic sensitivity and physically interpretable ENSO-precipitation relationships in the Colombian Andes and Orinoquia**.

The study quantifies how monthly standardized precipitation-anomaly sensitivity to ENSO differs between the Colombian Andes and Orinoquia, evaluates CHIRPS against IDEAM references, applies robust ONI lag inference, and compares temporally validated interpretable regional models.

## Repository Contents

- `scripts/`: analysis and packaging scripts used in the Article 1 workflow.
- `docs/`: audit documents, manuscript draft, final figure/table plan, and LaTeX integration notes.
- `data/processed/`: lightweight derived datasets needed for reproducibility checks.
- `data/raw/regions/`: Andes and Orinoquia region definitions.
- `outputs/figures/main/`: nine main figures selected for the manuscript.
- `outputs/tables/main/`: four main tables selected for the manuscript.
- `outputs/figures/supplementary/`: curated supplementary figures.
- `outputs/tables/supplementary/`: curated supplementary tables.

## Main Reproduction Command

After placing external raw data in the expected folders, run:

```powershell
python scripts\\run_article_pipeline.py article_1_hydroclimate --force
```

For the final-paper assets only:

```powershell
python scripts\\run_pipeline.py --steps 57 58 59 --force
```

## Key Results

- The Andes show stronger and more seasonally coherent ENSO-related precipitation-anomaly sensitivity than Orinoquia.
- Robust ONI lag inference identifies Andes annual lag-1 sensitivity (r = -0.374), DJF lag-2 sensitivity (r = -0.506), and JJA lag-1 sensitivity (r = -0.501).
- Orinoquia shows weaker associations, with annual lag-1 r = -0.113 and SON lag-4 r = -0.241.
- Temporally validated interpretable models improve skill mainly in Andes: climate-index + ERA5 predictors reach R2 = 0.503, compared with R2 = 0.137 for ONI-only models.
- CHIRPS is described as consistent with IDEAM references for regional analysis, but the comparison is not framed as strict independent validation unless station independence from CHIRPS/GPCC calibration sources is documented.

## Citation

The final citation and DOI will be added after journal submission or repository release.

## Contact

Karen De los Rios, Pontificia Universidad Javeriana, Bogota, Colombia.
"""


def build_data_availability() -> str:
    return """# Data Availability

## Included

This GitHub reproduction package includes:

- Final main and supplementary tables.
- Final main and supplementary figures.
- Lightweight derived regional datasets.
- Region GeoJSON files used to define Andes and Orinoquia domains.
- Scripts required to reconstruct the Article 1 workflow.

## Excluded Raw or Large Data

The following files are not redistributed here because they are large, external, or subject to provider terms:

- Raw CHIRPS NetCDF files: https://data.chc.ucsb.edu/products/CHIRPS-2.0/
- Raw ERA5 NetCDF files: https://cds.climate.copernicus.eu/
- Raw IDEAM station data: https://www.datos.gov.co/
- IDEAM-associated gridded precipitation product: consult IDEAM terms and access channels.
- Raw DEM files: Copernicus DEM / public data access channels.
- Large processed station-pixel pair files generated locally from IDEAM and CHIRPS.

## Expected Local Data Layout

Place raw and restricted files under:

```text
data/raw/chirps/
data/raw/era5/
data/raw/IDEAM/
data/raw/ideam_stations/
data/raw/dem/
data/raw/regions/
data/raw/shapefiles/
```

The Article 1 workflow rebuilds derived data in `data/processed/` and final outputs in `outputs/`.

## CHIRPS-IDEAM Independence Note

CHIRPS-IDEAM results should be described as comparison/evaluation. Strict independent validation is not assumed because station data may have contributed directly or indirectly to CHIRPS/GPCC calibration sources.
"""


def build_reproducibility() -> str:
    return """# Reproducibility Workflow

## Environment

Create a Python environment with the packages in `requirements.txt`. The original local project used:

```powershell
python
```

## Article 1 Pipeline

Run the complete Article 1 route:

```powershell
python scripts\\run_article_pipeline.py article_1_hydroclimate --force
```

Run with supplementary analyses:

```powershell
python scripts\\run_article_pipeline.py article_1_hydroclimate --include-supplement --force
```

## Final Assets

The final manuscript-facing assets are produced by:

```powershell
python scripts\\run_pipeline.py --steps 57 58 59 --force
```

## Output Expectations

- Main figures: `outputs/figures/main/`
- Main tables: `outputs/tables/main/`
- Supplementary figures: `outputs/figures/supplementary/`
- Supplementary tables: `outputs/tables/supplementary/`
- Audit and manuscript notes: `docs/`

## Statistical Framing

The confirmatory axis is ONI lag sensitivity for Andes vs Orinoquia. MJO, classification, extremes, detailed topographic spatial modeling, changepoints, and causal diagnostics are supplementary or exploratory.
"""


def build_citation() -> str:
    return f"""cff-version: 1.2.0
message: "If you use this software or derived material, please cite the associated article and repository."
title: "Regional hydroclimatic ENSO-precipitation sensitivity in the Colombian Andes and Orinoquia"
version: 1.0.0
date-released: {date.today().isoformat()}
authors:
  - family-names: "De los Rios"
    given-names: "Karen"
    orcid: "https://orcid.org/0009-0001-3502-3814"
  - family-names: "Torres-Castillo"
    given-names: "Jonathan R."
  - family-names: "Rincon-Mejia"
    given-names: "Wendy J."
    orcid: "https://orcid.org/0009-0000-8466-360X"
  - family-names: "Celis-Montealegre"
    given-names: "Edwin R."
  - family-names: "Riano-Rivera"
    given-names: "Anela Johana"
    orcid: "https://orcid.org/0000-0003-2632-6976"
url: "https://github.com/TO-BE-UPDATED/enso_colombia_paper_vf"
repository-code: "https://github.com/TO-BE-UPDATED/enso_colombia_paper_vf"
license: "MIT"
"""


def build_license() -> str:
    return """MIT License

Copyright (c) 2026 Karen De los Rios and collaborators

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Note: this license applies to code and repository documentation. External raw
data remain governed by their original providers' licenses and terms.
"""


def build_gitignore() -> str:
    return """# Large or restricted local data
data/raw/
data/processed/ideam_station_monthly_precip.csv
data/processed/chirps_ideam_station_pairs_monthly.csv
data/processed/chirps_ideam_station_anomaly_pairs_monthly.csv
data/processed/chirps_anomaly_colombia.nc
data/processed/chirps_climatology.nc
data/processed/dem_mosaic.npy

# Local execution
scripts/.venv/
__pycache__/
*.pyc
*.log
*.aux
*.bbl
*.blg
*.out
"""


def write_requirements(records: list[dict]) -> None:
    source = BASE_DIR / "requirements.txt"
    if source.exists():
        copy_if_exists(source, TARGET / "requirements.txt", records, "requirements")
        return
    text = "\n".join(["numpy", "pandas", "xarray", "matplotlib", "scikit-learn", "geopandas", "shapely", "rasterio"])
    write_text(TARGET / "requirements.txt", text + "\n", records, "requirements")


def copy_tree_files(records: list[dict]) -> None:
    for name in SCRIPT_NAMES:
        copy_if_exists(BASE_DIR / "scripts" / name, TARGET / "scripts" / name, records, "script")

    for name in DOCS:
        copy_if_exists(BASE_DIR / "docs" / name, TARGET / "docs" / name, records, "document")

    for name in MAIN_FIGURES:
        copy_if_exists(FIGURES_DIR / "paper" / name, TARGET / "outputs" / "figures" / "main" / name, records, "main_figure")

    for name in MAIN_TABLES:
        copy_if_exists(TABLES_DIR / "paper_tables" / name, TARGET / "outputs" / "tables" / "main" / name, records, "main_table")

    supp_fig_dir = BASE_DIR / "hidrologia_paper_v2" / "supplementary_material" / "supplementary_figures"
    supp_tab_dir = BASE_DIR / "hidrologia_paper_v2" / "supplementary_material" / "supplementary_tables"
    for src in sorted(supp_fig_dir.glob("Figure_S*")):
        copy_if_exists(src, TARGET / "outputs" / "figures" / "supplementary" / src.name, records, "supplementary_figure")
    for src in sorted(supp_tab_dir.glob("Table_S*")):
        copy_if_exists(src, TARGET / "outputs" / "tables" / "supplementary" / src.name, records, "supplementary_table")

    for name in DERIVED_DATASETS:
        copy_if_exists(DATA_PROCESSED / name, TARGET / "data" / "processed" / name, records, "derived_dataset")

    for src in sorted((DATA_RAW / "regions").glob("*.geojson")):
        copy_if_exists(src, TARGET / "data" / "raw" / "regions" / src.name, records, "region_definition")


def write_data_manifest(records: list[dict]) -> None:
    processed_rows = []
    for path in sorted(DATA_PROCESSED.glob("*")):
        if path.is_file():
            include = path.name in DERIVED_DATASETS
            processed_rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "included_in_github_package": include,
                    "reason": "lightweight derived dataset" if include else "large, restricted, intermediate, or reproducible from raw inputs",
                }
            )
    out = TARGET / "data" / "processed_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(processed_rows).to_csv(out, index=False)
    records.append({"role": "data_manifest", "source": "generated", "destination": str(out.relative_to(TARGET)), "status": "generated", "bytes": out.stat().st_size, "sha256": sha256_file(out)})


def mirror_to_final_package() -> None:
    ensure_under(FINAL_TARGET, BASE_DIR / "hidrologia_paper_v2")
    if FINAL_TARGET.exists():
        shutil.rmtree(FINAL_TARGET)
    shutil.copytree(TARGET, FINAL_TARGET)


def main() -> None:
    records: list[dict] = []
    clean_target(TARGET)
    copy_tree_files(records)
    write_requirements(records)
    write_text(TARGET / "README.md", build_readme(), records, "readme")
    write_text(TARGET / "data_availability.md", build_data_availability(), records, "data_availability")
    write_text(TARGET / "reproducibility_workflow.md", build_reproducibility(), records, "reproducibility")
    write_text(TARGET / "CITATION.cff", build_citation(), records, "citation")
    write_text(TARGET / "LICENSE.md", build_license(), records, "license")
    write_text(TARGET / ".gitignore", build_gitignore(), records, "gitignore")
    write_data_manifest(records)

    manifest = TARGET / "MANIFEST.csv"
    pd.DataFrame(records).to_csv(manifest, index=False)
    mirror_to_final_package()

    print("=" * 72)
    print("GITHUB REPOSITORY MATERIAL PREPARED")
    print("=" * 72)
    print(f"Target: {TARGET}")
    print(f"Final package mirror: {FINAL_TARGET}")
    print(f"Records: {len(records)}")
    print(f"Copied/generated OK: {sum(1 for r in records if r['status'] in {'copied', 'generated'})}")
    print(f"Missing expected files: {sum(1 for r in records if r['status'] == 'missing')}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()

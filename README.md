# Regional hydroclimatic sensitivity of monthly precipitation anomalies to ENSO in the Colombian Andes and Orinoquia

This repository is the public results-reproducibility package for the manuscript:

**Regional hydroclimatic sensitivity of monthly precipitation anomalies to ENSO in the Colombian Andes and Orinoquia**  
Journal: *Hydrology*  
Manuscript ID: `hydrology-4350120`  
Authors: Karen De los Rios, Jonathan R. Torres-Castillo, Wendy J. Rincon-Mejia, Edwin R. Celis-Montealegre, Angela Johana Riano-Rivera, Cindy Lorena Gomez Heredia

## Study Objective

The study evaluates regional hydroclimatic sensitivity of monthly standardized precipitation anomalies to ENSO across the Colombian Andes and Orinoquia. It combines CHIRPS precipitation, IDEAM reference data, NOAA ENSO indices, ERA5 atmospheric diagnostics, regional masks, terrain summaries, diagnostic models, and interpretability analyses.

## Study Regions

The repository includes GeoJSON definitions for the Colombian Andes and Orinoquia domains under `data/region_definitions/`. These masks are used to aggregate gridded precipitation and atmospheric variables into regional anomaly series and to evaluate spatial sensitivity patterns.

## Workflow Overview

The analysis workflow covers:

1. CHIRPS--IDEAM comparison.
2. Regional standardized precipitation anomalies.
3. ENSO/ONI lag-correlation analysis.
4. ERA5 atmospheric diagnostics.
5. Elevation-stratified ENSO sensitivity.
6. Diagnostic modeling and interpretability.

## Reproducing the Analyses

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Place external raw datasets in the expected local folders described in `data/README_data.md`, respecting each provider's terms. Then run the pipeline scripts from the repository root. The main article workflow is:

```bash
python scripts/01_data_preprocessing/run_article_pipeline.py article_1_hydroclimate --force
```

Analysis-ready result files are provided in `outputs/`. Paper-facing figure and table folders are intentionally excluded so the repository focuses on reproducing and checking scientific results rather than rebuilding the manuscript layout.

## Software Dependencies

Core dependencies are listed in `requirements.txt`. The workflow uses Python packages including `numpy`, `pandas`, `xarray`, `matplotlib`, `scipy`, `scikit-learn`, `geopandas`, `shapely`, `rasterio`, `netCDF4`, and `cartopy` where available.

## Original Data Sources

- CHIRPS v2.0 from the Climate Hazards Group.
- ERA5 from the Copernicus Climate Data Store.
- ONI and ENSO indices from NOAA climate-data portals.
- IDEAM station data from IDEAM and Colombian open-data channels, subject to provider terms.
- Natural Earth boundary data.
- Bureau of Meteorology of Australia MJO RMM data, if used in supplementary exploratory analyses.

## Data Availability Note

Large raw NetCDF files are not redistributed. Restricted IDEAM station products are not redistributed. Selected derived regional datasets are provided only when redistribution is allowed. This repository contains selected derived products and analysis scripts; it does not replace official data repositories.

## Results Outputs

The package includes CSV outputs grouped by analysis domain, including CHIRPS--IDEAM validation, ENSO lag analysis, temporal model metrics, residual diagnostics, explainability summaries, atmospheric diagnostics, spatial-topography outputs, and exploratory diagnostics.

## Citing This Repository

Please cite the associated *Hydrology* article and this repository. Repository citation metadata are provided in `CITATION.cff`.

## Version

Current release: `v1.0`. This release corresponds to the accepted manuscript version and the Data Availability statement in the manuscript.

## Contact

Corresponding author: Karen De los Rios.

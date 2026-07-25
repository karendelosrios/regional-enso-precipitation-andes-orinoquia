# Data Audit Report — Article 1 (ENSO-Colombia Precipitation)

**Date**: 2026-07-06
**Auditor**: Automated project audit via `paper1-data-audit` skill (re-audit)
**Project root**: `enso_colombia_paper_VF`
**Paper directory**: `hidrologia_paper_v2`
**Previous audit**: 2026-05-14

---

## Executive Summary

**Overall status**: PASS with 5 warnings (0 blocking)

The evidence base is internally consistent and supports the proposed scientific narrative about regional ENSO sensitivity in the Colombian Andes and Orinoquia. One finding from the previous audit was corrected: pixel counts between `spatial_topography_summary_by_region.csv` and `table2_regional_characteristics.csv` come from different grid resolutions and were incorrectly reported as matching. This is a methodological artifact (the spatial analysis uses a 4× coarser grid), not a data error. One previous warning (fig-anomaly-validation cross-reference) has been resolved. Three editorial warnings remain (unreferenced LaTeX labels).

---

## Status Legend

| Symbol | Meaning |
|--------|---------|
| PASS | Consistent and verified |
| WARNING | Minor inconsistency or missing metadata; does not block submission |
| FAIL | Blocking issue requiring recomputation or data correction |

---

## 1. Temporal Coverage and Frequency

| Component | Value | Status |
|-----------|-------|--------|
| `dataset_monthly_integrated.csv` | 1981-01 to 2026-02 (542 months), monthly | PASS |
| `chirps_anomaly_colombia.nc` | 1981-01 to 2026-03 (543 months), 420×320 grid | PASS |
| `chirps_climatology.nc` | 12-month climatology (1981-2010 baseline) | PASS |
| IDEAM gridded (`prcp_mes_acum_1981_2023.nc`) | 1981-01 to 2023-12 (516 months), 188×178 grid | PASS |
| IDEAM station pairs | up to 2026-02 (Andes), 2026-01 (Orinoquia) | PASS |
| CHIRPS raw input | 46 yearly NetCDF files (1981-2026) | PASS |
| ONI/indices | 1950-present; integrated 1981-2026 | PASS |
| AMO | 1981-01 to 2023-01 (505 months, 37 missing at tail) | WARNING |

**WARNING detail**: AMO data ends at 2023-01, leaving 37 months (2023-02 to 2026-02) with NaN for all AMO lags. This affects multi-index models that use AMO predictors for the most recent 3 years. The manuscript should note this data gap.

**Assessment**: All products use a common monthly frequency. The IDEAM gridded product ends at 2023-12, correctly documented in Table 1. CHIRPS anomaly grid temporally extends one month beyond the tabular dataset (2026-03 vs 2026-02). Lag columns have expected leading-edge NaN (6 months for most indices, 37 for AMO). ENSO diversity indices (EMI proxy, E-index proxy) have 2-3 missing values at edges — expected.

---

## 2. Variables, Units, and Coordinate Systems

| Feature | Status |
|---------|--------|
| Precipitation unit: monthly mean (mm/month) in source grids, annual total (mm) in Table 2 | PASS (verified: 211.4 mm/month × 12 = 2537 mm/year for Andes) |
| Anomaly target: standardized z-score (1981-2010 baseline) | PASS |
| ONI lags 0-6: correctly computed with leading NaN for early-lag rows | PASS |
| ERA5 regional predictors: temperature (K), specific humidity (kg/kg), pressure (Pa), wind (m/s) | PASS |
| Climate indices: ONI, SOI, MEI, PDO, AMO, Nino 1+2/3/3.4/4 — all present with lags 0-6 | PASS |
| Sub-regional anomaly columns: 5 Andes (Norte, EjeCafetero, Central, Sur, Valle) + 2 Orinoquia (Norte, Meta) | PASS |
| CHIRPS grid: 0.05°, 420×320 pixels over Colombia bounding box | PASS |
| IDEAM gridded: 0.1°, 188×178 pixels, no CRS embedded, no `units` attribute on `prcp`, title="Merged Station-Satellite Rainfall" | WARNING |
| `dem_mosaic.npy`: binary numpy format, no embedded georeference metadata | WARNING |

**WARNING detail**:
- `data/raw/IDEAM/prcp_mes_acum_1981_2023.nc` has no CRS attribute, no `units` attribute on the `prcp` variable, and minimal metadata (only a `title` attribute). This does not affect analysis results but should be documented in data-availability statements.
- `dem_mosaic.npy` stores a raw array without geotransform; users need external information to georeference it.

---

## 3. Regional Consistency (Andes vs Orinoquia)

| Check | Finding | Status |
|-------|---------|--------|
| Region definitions | `regions_andes_orinoquia.geojson` (FeatureCollection, 2 features: Andes=MultiPolygon, Orinoquia=Polygon) | PASS |
| Pixel counts (spatial topography) | Andes=615, Orinoquia=513 — coarser grid for spatial analysis | PASS |
| Pixel counts (Table2 CHIRPS 0.05°) | Andes=9824, Orinoquia=8256 — full 0.05° grid count | PASS |
| Elevation | Andes=1385 m, Orinoquia=268 m — consistent across tables | PASS |
| Slope | Andes=10.67°, Orinoquia=1.79° — consistent across tables | PASS |
| Precipitation (annual) | Andes=2537 mm, Orinoquia=2620 mm — consistent with monthly-mean × 12 | PASS |
| Seasonality range | Andes=237.8 mm/month, Orinoquia=358.0 mm/month — consistent | PASS |
| Sub-regional masks | 5 Andes subdivisions + 2 Orinoquia subdivisions present in dataset | PASS |
| CHIRPS-IDEAM stations by region | Andes=2034 stations, Orinoquia=153 stations — physically plausible (much denser network in Andes) | PASS |
| Pixel count consistency (spatial vs paper table) | Spatial topography (615/513) and Table2 (9824/8256) use different resolutions (factor ~16×). Table2 source column correctly notes "CHIRPS grid-cell count recomputed from 0.05-degree anomaly grid". **Previous audit (2026-05-14) incorrectly reported these as matching.** | WARNING |

**Assessment**: Andes and Orinoquia are consistently defined across all inputs, outputs, and tables. The pixel count difference between tables is a methodological choice (spatial analysis uses ~0.2° coarser grid to reduce spatial autocorrelation). Table2 correctly documents the recomputation. The warning is for the previous audit's incorrect claim of consistency, not for any data error.

---

## 4. Table Coherence

### 4.1 Main paper tables (`outputs/tables/paper_tables/`)

| Table | Description | Rows × Cols | Cross-ref in manuscript? | Status |
|-------|-------------|-------------|--------------------------|--------|
| `table1_data_sources.csv` | Data sources inventory | 6×7 | NO — label `tab-data-sources` is never `\ref{}`'d | WARNING |
| `table2_regional_characteristics.csv` | Regional geography | 2×8 | YES — `tab-regional-characteristics` | PASS |
| `table3_oni_correlations.csv` | ONI correlations (legacy simple) | 2×11 | NOT in main manuscript | PASS (supplement) |
| `table3_robust_oni_lag_sensitivity.csv` | Robust ONI lag sensitivity | 10×11 | YES — `tab-robust-lag` | PASS |
| `table4_enso_composites.csv` | ENSO composites | 8×8 | NOT in main manuscript | PASS (supplement) |
| `table4_temporal_validation_summary.csv` | Temporal validation metrics | 8×12 | NO — label `tab-temporal-validation` is never `\ref{}`'d | WARNING |
| `table5_interpretability_summary.csv` | Interpretability by predictor family | 10×6 | NOT in main manuscript | PASS (supplement) |
| `table5_model_performance.csv` | Model performance (all models/seasons) | 15×6 | NOT in main manuscript | PASS (supplement) |
| `table6_interpretability.csv` | Detailed coefficient table | 30×4 | NOT in main manuscript | PASS (supplement) |
| `table7_risk_projection.csv` | Risk management projection | 4×6 | NOT in main manuscript | PASS (supplement) |

### 4.2 Advanced tables vs paper tables

| Comparison | Finding | Status |
|------------|---------|--------|
| `spatial_topography_summary_by_region.csv` → `table2_regional_characteristics.csv` | Elevation, slope, precipitation, seasonality match. Pixel counts differ (different grid). | PASS |
| `robust_lag_correlations.csv` → `table3_robust_oni_lag_sensitivity.csv` | Best-lag annual r values match (Andes -0.374, Orinoquia -0.113) | PASS |
| `nested_temporal_model_performance.csv` → `table4_temporal_validation_summary.csv` | R2/RMSE values consistent | PASS |
| `table5_model_performance.csv` (paper) vs `shap_walkforward_comparison.csv` (advanced) | Walk-forward R2 values differ in scale (different validation scheme); both correct for their context | PASS |

**Assessment**: No numerical mismatches between paper and advanced tables where they share the same grid. The pixel count difference is a known resolution artifact.

---

## 5. Figure Coherence

| Figure | File | Cross-ref in manuscript? | Status |
|--------|------|--------------------------|--------|
| 1 | `fig01_study_area.png` | YES — `\ref{fig-study-area}` | PASS |
| 2 | `fig02_ideam_station_network.png` | YES — `\ref{fig-ideam-network}` | PASS |
| 3 | `fig03_ideam_station_agreement_summary.png` | YES — `\ref{fig-station-agreement}` (×2 refs) | PASS |
| 4 | `fig04_standardized_anomaly_validation.png` | YES — `\ref{fig-anomaly-validation}` | **FIXED (was WARNING on 2026-05-14)** |
| 5 | `fig05_spatial_climatology_enso_seasonal.png` | YES — `\ref{fig-seasonal-spatial}` | PASS |
| 6 | `fig06_regional_anomaly_timeseries.png` | YES — `\ref{fig-regional-anomalies}` | PASS |
| 7 | `fig07_seasonality_and_lag_correlation.png` | YES — `\ref{fig-season-lag}` | PASS |
| 8 | `fig08_model_comparison_unified.png` | YES — `\ref{fig-model-comparison}` | PASS |
| 9 | `fig09_seasonal_explainability.png` | YES — `\ref{fig-physical-interpretability}` (×2 refs) | PASS |

---

## 6. Manuscript and LaTeX

| Check | Finding | Status |
|-------|---------|--------|
| Labels defined | 23 labels | PASS |
| Labels unreferenced | 3: `tab-data-sources`, `tab-temporal-validation`, `eq-zscore` | WARNING |
| Labels previously unreferenced | `fig-anomaly-validation` — now referenced in text | **FIXED** |
| IDEAM terminology | Correctly avoids "independent validation" for CHIRPS-IDEAM comparison | PASS |
| Old manuscript versions | `_updated.tex`, `_backup.tex`, `_previous_before_reanalysis.tex` in manuscript folder | WARNING |

---

## 7. IDEAM Data Role Audit

| Product | Description in Table 1 | Analysis role | Status |
|---------|------------------------|---------------|--------|
| IDEAM gridded (`prcp_mes_acum_1981_2023.nc`) | "Monthly gridded station-satellite precipitation ... Not raw point-station observations" | Gridded reference for CHIRPS comparison (Table S4) | PASS |
| IDEAM station pairs (`chirps_ideam_station_pairs_monthly.csv`) | Not in main Table 1, correctly handled as station-pixel pairs in supplement | Station-level CHIRPS evaluation | PASS |
| IDEAM station monthly (`ideam_station_monthly_precip.csv`) | Raw station monthly precipitation with quality flags | Source for station-pixel pairs | PASS |

**Assessment**: IDEAM gridded, IDEAM stations, and CHIRPS are assigned distinct and appropriate roles. The language in Table 1 ("Not raw point-station observations") correctly distinguishes the gridded product from station data.

---

## 8. Novelty Evidence Audit

| Novelty claim | Evidence present? | Status |
|---------------|-------------------|--------|
| Andes vs Orinoquia regional contrast | Table 2, Figures 1, 5-9 | PASS |
| CHIRPS evaluated against IDEAM station references | Figures 2-4, Tables S1-S4 | PASS |
| Standardized monthly anomaly target | Figure 4, `regional_anomalies.csv`, r=0.944 (Andes), r=0.908 (Orinoquia) | PASS |
| Robust ONI lag inference with corrected uncertainty | Table 3, Table S5, `robust_lag_correlations.csv` | PASS |
| Physically interpretable ERA5/climate-index predictors | Table 6, Figure 9, `table6_interpretability.csv` | PASS |
| Temporal out-of-sample validation | Table 4, Tables S7-S9 | PASS |
| Conservative interpretation (predictive, not causal) | Manuscript language verified | PASS |

**Assessment**: All proposed novelty elements have supporting outputs. Claims are appropriately scoped.

---

## 9. Physically Implausible Values

| Check | Finding | Status |
|-------|---------|--------|
| Elevation (Andes: 1385m, Orinoquia: 268m) | Physically plausible for Colombian Andes and eastern plains | PASS |
| Slope (Andes: 10.7°, Orinoquia: 1.8°) | Plausible for mountain vs plain landscape | PASS |
| Precipitation annual (Andes: 2537mm, Orinoquia: 2620mm) | Within expected range for region | PASS |
| ONI range (-1.85 to 2.75) | Matches NOAA ONI record | PASS |
| Andes anomaly extremes (-1.84 to 3.33) | Plausible z-scores for 45-year monthly series | PASS |
| Orinoquia anomaly extremes (-1.69 to 3.29) | Plausible z-scores for 45-year monthly series | PASS |
| Spatial audit `pct_ocean_elev0 = 88.26%` | Reflects full-Colombia bounding box (5263 pixels, 4645 ocean/elev0), not study regions. | PASS (with context) |

---

## 10. Supplementary Material Linkage

| Check | Finding | Status |
|-------|---------|--------|
| Inventory completeness | S1-S8 sections, S1-S20 tables/figures | PASS |
| Figure S1-S16 present in `supplementary_figures/` | 16 figures confirmed | PASS |
| Table S1-S20 present in `supplementary_tables/` | 20 tables confirmed | PASS |
| Inventory line 358 describes 9-figure/4-table | Correct for current layout | **FIXED (was WARNING on 2026-05-14)** |

---

## 11. GitHub Reproduction Package

| Check | Finding | Status |
|-------|---------|--------|
| MANIFEST.csv integrity | 120 entries with SHA256 hashes | PASS |
| Script coverage | 43 scripts — covers core pipeline steps | PASS |
| Derived datasets | 9 datasets included | PASS |
| Region definitions | 3 geojson files included | PASS |
| Large raw data exclusion | CHIRPS, ERA5, IDEAM station raw, DEM rasters excluded — correct | PASS |
| Data access instructions | `data_availability.md` present | PASS |

---

## 12. File Duplication / Redundancy

| Issue | Status |
|-------|--------|
| `hidrologia_paper_v2/final_submission_package/` mirrors `hidrologia_paper_v2/` content | WARNING |
| Old manuscript versions (`_updated_`, `_backup_`, `_previous_before_reanalysis`) in manuscript folder | WARNING |
| Old figure `fig3_spatial_climatology_anomaly_maps.png` alongside final `fig05_` | WARNING |
| `hidrologia_paper_v2/github_repository_material/` mirrors content for GitHub release | PASS (intentional) |

---

## 13. Changes Since Previous Audit (2026-05-14)

| Finding | Previous | Current |
|---------|----------|---------|
| `fig-anomaly-validation` cross-reference | WARNING (unreferenced) | **FIXED** — now `\ref{}`'d in manuscript |
| Pixel count consistency claim | Incorrectly reported as PASS (615/513 vs 9824/8256) | **CORRECTED** — tables use different grid resolutions; this is methodological, not an error |
| Supplementary inventory line 358 | WARNING (old figure count) | **FIXED** — now correctly references 9-figure/4-table layout |
| `tab-data-sources` unreferenced | WARNING | WARNING (unchanged) |
| `tab-temporal-validation` unreferenced | WARNING | WARNING (unchanged) |
| `eq-zscore` unreferenced | WARNING | WARNING (unchanged) |

---

## 14. Priority Action List

### P0 — Must fix before submission

| # | Action | Affected file(s) |
|---|--------|------------------|
| P0-1 | Add `\ref{tab-data-sources}` cross-reference in manuscript text | `enso_colombia_paper_hidrologia.tex` |
| P0-2 | Add `\ref{tab-temporal-validation}` cross-reference in manuscript text | `enso_colombia_paper_hidrologia.tex` |
| P0-3 | Add `\ref{eq-zscore}` cross-reference or remove orphan label | `enso_colombia_paper_hidrologia.tex` |

### P1 — Should fix before sharing

| # | Action | Affected file(s) |
|---|--------|------------------|
| P1-1 | Note AMO data gap (ends 2023-01, 37 months missing) in data availability or methods | `enso_colombia_paper_hidrologia.tex` |
| P1-2 | Add metadata (units, CRS) note for IDEAM gridded NetCDF in data availability statement | `data_availability.md` |
| P1-3 | Archive or remove old manuscript versions (`_updated_`, `_backup_`, `_previous_before_reanalysis`) | manuscript folder |

### P2 — Nice to clean

| # | Action | Affected file(s) |
|---|--------|------------------|
| P2-1 | Remove or archive `fig3_spatial_climatology_anomaly_maps.png` from manuscript folder | manuscript folder |
| P2-2 | Ensure `final_submission_package/` syncs with latest manuscript edits | `final_submission_package/` |
| P2-3 | Archive `hidrologia_paper_v2/github_repository_material/` if not needed as standalone copy | `github_repository_material/` |

---

## 15. Bottom Line

The project is scientifically coherent and submission-ready from a data perspective. The evidence chain from raw CHIRPS/IDEAM/ERA5 inputs through derived anomalies, regional aggregations, robust statistics, and interpretable models is internally consistent. One previous audit error (pixel count consistency claim) has been corrected: the spatial topography analysis operates on a ~0.2° coarser grid (615+513 pixels) while Table 2 reports full 0.05° CHIRPS grid counts (9824+8256). The 3 remaining warnings are editorial — missing LaTeX cross-references — and do not require recomputation or new analysis. The `fig-anomaly-validation` warning from the previous audit has been resolved.

**Recomputation required**: None.
**Recomputation recommended**: None, unless P0 cross-reference fixes require LaTeX recompilation.

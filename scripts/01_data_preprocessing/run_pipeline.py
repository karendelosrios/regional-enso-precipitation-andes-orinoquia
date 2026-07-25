"""
Pipeline maestro reproducible para el proyecto ENSO-Colombia.

Uso:
    python run_pipeline.py                    # Ejecuta todo
    python run_pipeline.py --steps 03 04      # Solo pasos específicos
    python run_pipeline.py --force            # Ignora checkpoints

Checkpoints:
    data/processed/.checkpoint_STEP.json
    Contiene SHA256 de inputs y outputs para cada paso.
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import BASE_DIR, SCRIPTS_DIR, DATA_PROCESSED, FIGURES_DIR, TABLES_DIR, REGIONS_DIR, SHAPEFILES_DIR

CHECKPOINT_DIR = DATA_PROCESSED
FORCE = False

PIPELINE = [
    {
        "step": "52",
        "script": "52_prepare_article1_reanalysis.py",
        "description": "Preparar manifiesto y carpeta limpia de reanalisis Articulo 1",
        "inputs": [],
        "outputs": [],
    },
    {
        "step": "02",
        "script": "02_define_regions.py",
        "description": "Definir regiones Andes y Orinoquia desde shapefile IDEAM",
        "inputs": [DATA_PROCESSED.parent / "raw" / "shapefiles" / "departamento.shp"],
        "outputs": [
            DATA_PROCESSED.parent / "raw" / "regions" / "region_andes.geojson",
            DATA_PROCESSED.parent / "raw" / "regions" / "region_orinoquia.geojson",
        ],
    },
    {
        "step": "03",
        "script": "03_compute_climatology_anomaly.py",
        "description": "Climatologia 1981-2010 y anomalia estandarizada CHIRPS",
        "inputs": [],
        "outputs": [
            DATA_PROCESSED / "chirps_climatology.nc",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
            DATA_PROCESSED / "regional_anomalies.csv",
        ],
    },
    {
        "step": "04",
        "script": "04_integrate_oni_lags.py",
        "description": "Integrar ONI con rezagos 0-6 al dataset",
        "inputs": [DATA_PROCESSED / "regional_anomalies.csv"],
        "outputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
    },
    {
        "step": "06",
        "script": "06_download_dem.py",
        "description": "Descargar y procesar DEM Copernicus GLO-30",
        "inputs": [],
        "outputs": [
            DATA_PROCESSED / "topography_andes.csv",
            DATA_PROCESSED / "topography_orinoquia.csv",
        ],
    },
    {
        "step": "07",
        "script": "07_integrate_topography.py",
        "description": "Anadir columnas de topografia al dataset",
        "inputs": [
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
            DATA_PROCESSED / "topography_andes.csv",
            DATA_PROCESSED / "topography_orinoquia.csv",
        ],
        "outputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
    },
    {
        "step": "08",
        "script": "08_integrate_era5.py",
        "description": "Integrar promedios regionales ERA5 + humedad",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
    },
    {
        "step": "08b",
        "script": "08b_recompute_humidity_buck.py",
        "description": "Recomputar humedad especifica con Buck + hielo",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "09",
        "script": "09_diagnostic_analysis.py",
        "description": "Diagnostico estadistico (correlaciones, estacionalidad, VIF)",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "53",
        "script": "53_robust_correlation_inference.py",
        "description": "Inferencia robusta para correlaciones ENSO-rezago",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "robust_lag_correlations.csv",
            TABLES_DIR / "advanced" / "max_lag_correlation_tests.csv",
            TABLES_DIR / "advanced" / "fdr_hypothesis_families.csv",
            FIGURES_DIR / "advanced" / "robust_lag_correlation_ci.png",
        ],
    },
    {
        "step": "10",
        "script": "10_train_models.py",
        "description": "Entrenar modelos baseline con CV + tuning + SHAP",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "11",
        "script": "11_spatial_climatologies.py",
        "description": "Mapas CHIRPS: climatologias, composites ENSO y correlacion espacial",
        "inputs": [
            DATA_PROCESSED / "chirps_climatology.nc",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
        ],
        "outputs": [],
    },
    {
        "step": "12",
        "script": "12_compare_ideam.py",
        "description": "Comparacion CHIRPS vs referencia IDEAM gridded",
        "inputs": [
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
        ],
        "outputs": [
            FIGURES_DIR / "validation" / "correlation_map.png",
            FIGURES_DIR / "validation" / "rmse_map.png",
            FIGURES_DIR / "validation" / "bias_map.png",
            FIGURES_DIR / "validation" / "timeseries_comparison.png",
            FIGURES_DIR / "validation" / "scatter_comparison.png",
        ],
    },
    {
        "step": "13",
        "script": "13_extract_geofeatures.py",
        "description": "Extraer atributos geoespaciales y derivados topograficos",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
    },
    {
        "step": "14",
        "script": "14_train_refined.py",
        "description": "Modelos refinados, GAM y seleccion de variables",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "16",
        "script": "16_subregionalize.py",
        "description": "Subregionalizacion Andes/Orinoquia y correlaciones zonales",
        "inputs": [
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
        ],
        "outputs": [
            DATA_PROCESSED / "zonal_correlations.csv",
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
        ],
    },
    {
        "step": "17",
        "script": "17_train_zonal.py",
        "description": "Modelos por subregion climatica",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [DATA_PROCESSED / "zonal_model_results.csv"],
    },
    {
        "step": "20",
        "script": "20_nonstationarity_analysis.py",
        "description": "No-estacionariedad: Mann-Kendall, Pettitt, quiebres varianza",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "21",
        "script": "21_climate_region_clustering.py",
        "description": "Regiones climaticas por K-means (CHIRPS + DEM)",
        "inputs": [DATA_PROCESSED / "chirps_climatology.nc"],
        "outputs": [DATA_PROCESSED / "climate_cluster_anomalies.csv"],
    },
    {
        "step": "22",
        "script": "22_download_enso_diversity.py",
        "description": "Descargar EMI y E-index (diversidad ENSO)",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [DATA_PROCESSED / "enso_diversity_indices.csv"],
    },
    {
        "step": "24",
        "script": "24_transform_targets_reevaluate.py",
        "description": "Yeo-Johnson en targets y re-evaluacion",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "25",
        "script": "25_walkforward_all_models.py",
        "description": "Walk-forward completo para todos los modelos",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "26",
        "script": "26_residual_analysis.py",
        "description": "Analisis de residuales (ACF, heteroscedasticidad, QQ)",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "27",
        "script": "27_spatial_enso_topography_model.py",
        "description": "Sensibilidad espacial ENSO x topografia",
        "inputs": [
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
            DATA_PROCESSED / "chirps_climatology.nc",
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
        ],
        "outputs": [DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv"],
    },
    {
        "step": "28",
        "script": "28_integrate_climate_indices.py",
        "description": "Integrar indices climaticos limpios y rezagos al dataset principal",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
            DATA_PROCESSED.parent / "raw" / "indices" / "soi_monthly.csv",
            DATA_PROCESSED.parent / "raw" / "indices" / "amo_monthly.csv",
        ],
    },
    {
        "step": "29",
        "script": "29_model_comparison_oni_vs_multiindex.py",
        "description": "Comparar modelos ONI-only vs multi-index con walk-forward",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "54",
        "script": "54_nested_temporal_validation.py",
        "description": "Validacion temporal anidada/rolling para modelos regionales",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "nested_temporal_model_performance.csv",
            TABLES_DIR / "advanced" / "rolling_window_model_performance.csv",
            TABLES_DIR / "advanced" / "extreme_event_model_metrics.csv",
            FIGURES_DIR / "advanced" / "nested_temporal_skill_summary.png",
        ],
    },
    {
        "step": "30",
        "script": "30_gam_spatial_topography.py",
        "description": "GAM espacial para sensibilidad ENSO x topografia",
        "inputs": [DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv"],
        "outputs": [],
    },
    {
        "step": "31",
        "script": "31_shap_multi_index_analysis.py",
        "description": "SHAP multi-index para modelos principales",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "32",
        "script": "32_regional_seasonality_analysis.py",
        "description": "Estacionalidad regional: trimestres ENSO vs temporadas Andes/Orinoquia",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "regional_season_definition.csv",
            TABLES_DIR / "advanced" / "regional_monthly_climatology.csv",
            TABLES_DIR / "advanced" / "regional_seasonal_enso_correlations.csv",
            TABLES_DIR / "advanced" / "seasonality_summary_for_manuscript.csv",
            FIGURES_DIR / "advanced" / "fig32_regional_seasonality_climatology.png",
            FIGURES_DIR / "advanced" / "fig32_standard_vs_regional_season_correlations.png",
            FIGURES_DIR / "advanced" / "fig32_best_lag_by_regional_season.png",
        ],
    },
    {
        "step": "33",
        "script": "33_hydroclimate_sensitivity_clustering.py",
        "description": "Clustering suplementario de sensibilidad hidroclimatica ENSO-topografia",
        "inputs": [DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv"],
        "outputs": [
            DATA_PROCESSED / "hydroclimate_sensitivity_clusters.csv",
            TABLES_DIR / "advanced" / "cluster_model_selection.csv",
            TABLES_DIR / "advanced" / "cluster_profiles.csv",
            FIGURES_DIR / "advanced" / "fig33_cluster_summary_panel.png",
        ],
    },
    {
        "step": "34",
        "script": "34_hydroclimate_classification_confusion.py",
        "description": "Clasificacion hidroclimatica suplementaria y matrices de confusion",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "hydroclimate_classification_metrics.csv",
            TABLES_DIR / "advanced" / "hydroclimate_class_counts.csv",
            FIGURES_DIR / "advanced" / "fig34_classification_metrics.png",
            FIGURES_DIR / "advanced" / "fig34_per_class_recall.png",
            FIGURES_DIR / "advanced" / "fig34_classification_by_season.png",
            FIGURES_DIR / "advanced" / "fig34_cm_andes_Annual_LogReg.png",
            FIGURES_DIR / "advanced" / "fig34_cm_orinoquia_Annual_LogReg.png",
        ],
    },
    {
        "step": "35",
        "script": "35_chirps_ideam_validation_metrics.py",
        "description": "Metricas CHIRPS-IDEAM por region y temporada para Hydrology",
        "inputs": [
            DATA_PROCESSED.parent / "raw" / "ideam" / "prcp_mes_acum_1981_2023.nc",
            DATA_PROCESSED / "chirps_climatology.nc",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
            DATA_PROCESSED.parent / "raw" / "regions" / "regions_andes_orinoquia.geojson",
        ],
        "outputs": [
            TABLES_DIR / "advanced" / "chirps_ideam_validation_metrics_by_region_season.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_pixel_metrics.csv",
            FIGURES_DIR / "advanced" / "fig35_chirps_ideam_validation_metrics.png",
        ],
    },
    # === ANALISIS DEL MATEMATICO (scripts 36-45) ===
    {
        "step": "36",
        "script": "36_gam_bootstrap_ci.py",
        "description": "Bootstrap CI para R2 e importancia del GAM espacial",
        "inputs": [DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "gam_bootstrap_r2_ci.csv",
            TABLES_DIR / "advanced" / "gam_bootstrap_importance_ci.csv",
        ],
    },
    {
        "step": "37",
        "script": "37_bayesian_hierarchical.py",
        "description": "Modelo jerarquico bayesiano: anomalia ~ ONI + MEI + AMO",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "bayesian_model_summary.csv",
            TABLES_DIR / "advanced" / "bayesian_parameter_posteriors.csv",
        ],
    },
    {
        "step": "38",
        "script": "38_block_cv_temporal.py",
        "description": "Validacion cruzada temporal: hv-block vs walk-forward vs LOYO",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "block_cv_performance.csv",
            TABLES_DIR / "advanced" / "block_cv_vs_walkforward.csv",
        ],
    },
    {
        "step": "39",
        "script": "39_causality_enso_precip.py",
        "description": "Causalidad ENSO-precip: Granger + Convergent Cross-Mapping",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "granger_causality_results.csv",
            TABLES_DIR / "advanced" / "ccm_results.csv",
        ],
    },
    {
        "step": "40",
        "script": "40_spatial_autocorrelation.py",
        "description": "Autocorrelacion espacial: Moran I + LISA sobre r_best",
        "inputs": [DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "moran_i_results.csv",
            TABLES_DIR / "advanced" / "lisa_clusters_abs_best_r.csv",
        ],
    },
    {
        "step": "41",
        "script": "41_model_comparison_tests.py",
        "description": "Diebold-Mariano + Clark-West: ONI-only vs Multi-index",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "diebold_mariano_results.csv",
            TABLES_DIR / "advanced" / "clark_west_results.csv",
        ],
    },
    {
        "step": "42",
        "script": "42_bayesian_variable_selection.py",
        "description": "Seleccion bayesiana de predictores spike-and-slab",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "spike_slab_probabilities.csv",
            TABLES_DIR / "advanced" / "selected_predictors.csv",
        ],
    },
    {
        "step": "43",
        "script": "43_changepoint_detection.py",
        "description": "Deteccion de puntos de cambio PELT + Binary Segmentation",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [TABLES_DIR / "advanced" / "changepoint_pelt_results.csv"],
    },
    {
        "step": "44",
        "script": "44_extreme_value_enso.py",
        "description": "Valores extremos GEV/GPD condicionados a fase ENSO",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [
            TABLES_DIR / "advanced" / "gev_parameters_enso.csv",
            TABLES_DIR / "advanced" / "gpd_exceedance_rates.csv",
        ],
    },
    {
        "step": "45",
        "script": "45_formal_residual_diagnostics.py",
        "description": "Diagnostico formal de residuales Ljung-Box BP RESET JB DW",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [TABLES_DIR / "advanced" / "residual_formal_diagnostics.csv"],
    },
    {
        "step": "47",
        "script": "47_download_clean_ideam_stations.py",
        "description": "Descargar, limpiar y agregar precipitacion diaria IDEAM por estacion",
        "inputs": [
            DATA_PROCESSED.parent / "raw" / "regions" / "regions_andes_orinoquia.geojson",
        ],
        "outputs": [
            DATA_PROCESSED.parent / "raw" / "ideam_stations" / "PrecipitacionNacionalDiaria.zip",
            DATA_PROCESSED.parent / "raw" / "ideam_stations" / "ideam_station_catalog_hp9r-jxuu.csv",
            DATA_PROCESSED.parent / "raw" / "ideam_stations" / "source_metadata.md",
            DATA_PROCESSED / "ideam_station_monthly_precip.csv",
            TABLES_DIR / "advanced" / "ideam_station_inventory.csv",
            TABLES_DIR / "advanced" / "ideam_station_coverage_by_region.csv",
            FIGURES_DIR / "advanced" / "fig36_ideam_station_map.png",
            FIGURES_DIR / "advanced" / "fig36_ideam_station_coverage.png",
        ],
    },
    {
        "step": "46",
        "script": "46_validate_chirps_against_ideam_stations.py",
        "description": "Comparacion punto-pixel CHIRPS vs estaciones IDEAM",
        "inputs": [
            DATA_PROCESSED / "ideam_station_monthly_precip.csv",
            DATA_PROCESSED.parent / "raw" / "chirps" / "chirps-v2.0.1981.monthly.nc",
            DATA_PROCESSED.parent / "raw" / "chirps" / "chirps-v2.0.2026.monthly.nc",
            DATA_PROCESSED.parent / "raw" / "regions" / "regions_andes_orinoquia.geojson",
        ],
        "outputs": [
            DATA_PROCESSED / "chirps_ideam_station_pairs_monthly.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_station.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region_season.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_station_validation_sensitivity.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_validation_station_vs_gridded_summary.csv",
            FIGURES_DIR / "advanced" / "fig46_chirps_ideam_station_scatter.png",
            FIGURES_DIR / "advanced" / "fig46_chirps_ideam_station_metrics_map.png",
            FIGURES_DIR / "advanced" / "fig46_chirps_ideam_station_bias_by_month.png",
            FIGURES_DIR / "advanced" / "fig46_chirps_ideam_station_validation_summary.png",
        ],
    },
    {
        "step": "48",
        "script": "48_mjo_exploratory_supplement.py",
        "description": "Analisis exploratorio MJO para material suplementario",
        "inputs": [
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
            DATA_PROCESSED.parent / "raw" / "indices" / "mjo_rmm_daily.csv",
        ],
        "outputs": [
            DATA_PROCESSED / "mjo_monthly_exploratory.csv",
            TABLES_DIR / "advanced" / "mjo_exploratory_summary.csv",
            TABLES_DIR / "advanced" / "mjo_phase_region_summary.csv",
            FIGURES_DIR / "advanced" / "figS22_mjo_activity_precip_anomalies.png",
            FIGURES_DIR / "advanced" / "figS23_mjo_phase_by_region.png",
        ],
    },
    {
        "step": "49",
        "script": "49_station_chirps_anomaly_composite.py",
        "description": "Composite de anomalias mensuales IDEAM estaciones vs CHIRPS",
        "inputs": [DATA_PROCESSED / "chirps_ideam_station_pairs_monthly.csv"],
        "outputs": [
            DATA_PROCESSED / "chirps_ideam_station_anomaly_pairs_monthly.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_station_anomaly_monthly_summary.csv",
            TABLES_DIR / "advanced" / "chirps_ideam_station_anomaly_validation_by_region.csv",
            FIGURES_DIR / "advanced" / "fig49_chirps_ideam_station_anomaly_composite.png",
        ],
    },
    {
        "step": "50",
        "script": "50_spatial_climatology_anomaly_maps.py",
        "description": "Mapas CHIRPS de climatologia estacional/mensual y contrastes ENSO",
        "inputs": [
            DATA_PROCESSED / "chirps_climatology.nc",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
        ],
        "outputs": [
            FIGURES_DIR / "paper" / "fig3_spatial_climatology_anomaly_maps.png",
            FIGURES_DIR / "paper" / "fig05_spatial_climatology_enso_seasonal.png",
            FIGURES_DIR / "advanced" / "figS24_monthly_chirps_climatology_maps.png",
            TABLES_DIR / "advanced" / "spatial_climatology_anomaly_map_summary.csv",
        ],
    },
    {
        "step": "97",
        "script": "97_advanced_analysis.py",
        "description": "Analisis avanzado consolidado",
        "inputs": [DATA_PROCESSED / "dataset_monthly_integrated.csv"],
        "outputs": [],
    },
    {
        "step": "99",
        "script": "99_generate_all_paper_figures.py",
        "description": "Generar tablas y figuras finales del manuscrito",
        "inputs": [
            DATA_PROCESSED / "dataset_monthly_integrated.csv",
            DATA_PROCESSED / "chirps_anomaly_colombia.nc",
            DATA_PROCESSED / "chirps_climatology.nc",
        ],
        "outputs": [
            TABLES_DIR / "paper_tables" / "table1_data_sources.csv",
            TABLES_DIR / "paper_tables" / "table2_regional_characteristics.csv",
            TABLES_DIR / "paper_tables" / "table3_oni_correlations.csv",
            TABLES_DIR / "paper_tables" / "table4_enso_composites.csv",
            TABLES_DIR / "paper_tables" / "table5_model_performance.csv",
            TABLES_DIR / "paper_tables" / "table6_interpretability.csv",
            TABLES_DIR / "paper_tables" / "table7_risk_projection.csv",
            FIGURES_DIR / "paper" / "fig1_study_area.png",
            FIGURES_DIR / "paper" / "fig2_chirps_ideam_validation.png",
            FIGURES_DIR / "paper" / "fig3_seasonal_cycle.png",
            FIGURES_DIR / "paper" / "fig4_timeseries_enso.png",
            FIGURES_DIR / "paper" / "fig5_correlation_lag_season.png",
            FIGURES_DIR / "paper" / "fig6_spatial_correlation.png",
            FIGURES_DIR / "paper" / "fig7_enso_composites.png",
            FIGURES_DIR / "paper" / "fig8_enso_dominance_map.png",
            FIGURES_DIR / "paper" / "fig9_feature_importance.png",
            FIGURES_DIR / "paper" / "fig10_observed_vs_predicted.png",
        ],
    },
    {
        "step": "56",
        "script": "56_refine_geography_figures.py",
        "description": "Refinar figuras geograficas de area de estudio y poligonos",
        "inputs": [
            REGIONS_DIR / "regions_andes_orinoquia.geojson",
            SHAPEFILES_DIR / "departamento.shp",
        ],
        "outputs": [
            FIGURES_DIR / "paper" / "fig01_study_area.png",
            FIGURES_DIR / "paper" / "fig01_study_area_refined.png",
            FIGURES_DIR / "advanced" / "figS_study_area_refined.png",
            TABLES_DIR / "advanced" / "study_region_geography_summary.csv",
        ],
    },
    {
        "step": "57",
        "script": "57_build_final_article_assets.py",
        "description": "Construir tablas, figuras y captions finales del Articulo 1",
        "inputs": [
            TABLES_DIR / "advanced" / "robust_lag_correlations.csv",
            TABLES_DIR / "advanced" / "max_lag_correlation_tests.csv",
            TABLES_DIR / "advanced" / "nested_temporal_model_performance.csv",
            TABLES_DIR / "paper_tables" / "table6_interpretability.csv",
        ],
        "outputs": [
            TABLES_DIR / "paper_tables" / "table3_robust_oni_lag_sensitivity.csv",
            TABLES_DIR / "paper_tables" / "table4_temporal_validation_summary.csv",
            TABLES_DIR / "paper_tables" / "table5_interpretability_summary.csv",
            FIGURES_DIR / "paper" / "fig04_robust_oni_lag_sensitivity.png",
            FIGURES_DIR / "paper" / "fig08_temporal_validation_summary.png",
            BASE_DIR / "docs" / "ARTICLE1_FINAL_FIGURES_TABLES_CAPTIONS.md",
        ],
    },
    {
        "step": "58",
        "script": "58_build_supplementary_material.py",
        "description": "Construir material suplementario y puente LaTeX del Articulo 1",
        "inputs": [
            TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region.csv",
            TABLES_DIR / "advanced" / "robust_lag_correlations.csv",
            TABLES_DIR / "advanced" / "rolling_window_model_performance.csv",
            TABLES_DIR / "advanced" / "hydroclimate_classification_metrics.csv",
            TABLES_DIR / "advanced" / "mjo_exploratory_correlations.csv",
            TABLES_DIR / "advanced" / "spatial_topography_model_performance.csv",
        ],
        "outputs": [
            BASE_DIR / "docs" / "ARTICLE1_SUPPLEMENTARY_MATERIALS.md",
            BASE_DIR / "docs" / "ARTICLE1_LATEX_TEMPLATE_INTEGRATION.md",
            BASE_DIR / "submission_kit" / "supplement" / "article1_supplementary_materials.md",
            BASE_DIR / "hidrologia_paper_v2" / "supplementary_material" / "article1_supplementary_materials.tex",
        ],
    },
    {
        "step": "59",
        "script": "59_prepare_github_repository_material.py",
        "description": "Preparar paquete reproducible para GitHub del Articulo 1",
        "inputs": [
            BASE_DIR / "docs" / "ARTICLE1_MANUSCRIPT_DRAFT.md",
            BASE_DIR / "docs" / "ARTICLE1_SUPPLEMENTARY_MATERIALS.md",
            TABLES_DIR / "paper_tables" / "table3_robust_oni_lag_sensitivity.csv",
            TABLES_DIR / "paper_tables" / "table4_temporal_validation_summary.csv",
            FIGURES_DIR / "paper" / "fig04_robust_oni_lag_sensitivity.png",
            FIGURES_DIR / "paper" / "fig08_temporal_validation_summary.png",
        ],
        "outputs": [
            BASE_DIR / "hidrologia_paper_v2" / "github_repository_material" / "README.md",
            BASE_DIR / "hidrologia_paper_v2" / "github_repository_material" / "MANIFEST.csv",
            BASE_DIR / "hidrologia_paper_v2" / "final_submission_package" / "github_repository_material" / "README.md",
        ],
    },
    {
        "step": "60",
        "script": "60_build_mdpi_latex_manuscript.py",
        "description": "Migrar manuscrito actualizado al template LaTeX MDPI",
        "inputs": [
            TABLES_DIR / "paper_tables" / "table1_data_sources.csv",
            TABLES_DIR / "paper_tables" / "table2_regional_characteristics.csv",
            TABLES_DIR / "paper_tables" / "table3_robust_oni_lag_sensitivity.csv",
            TABLES_DIR / "paper_tables" / "table4_temporal_validation_summary.csv",
            TABLES_DIR / "paper_tables" / "table5_interpretability_summary.csv",
            FIGURES_DIR / "paper" / "fig01_study_area.png",
            FIGURES_DIR / "paper" / "fig04_robust_oni_lag_sensitivity.png",
            BASE_DIR / "hidrologia_paper_v2" / "manuscript" / "references.bib",
        ],
        "outputs": [
            BASE_DIR / "hidrologia_paper_v2" / "manuscript" / "enso_colombia_paper_hidrologia.tex",
            BASE_DIR / "hidrologia_paper_v2" / "manuscript" / "enso_colombia_paper_hidrologia_updated.tex",
            BASE_DIR / "hidrologia_paper_v2" / "final_submission_package" / "manuscript" / "enso_colombia_paper_hidrologia.tex",
            BASE_DIR / "docs" / "ARTICLE1_LATEX_MIGRATION_STATUS.md",
        ],
    },
    {
        "step": "55",
        "script": "55_build_submission_package.py",
        "description": "Construir esqueleto del kit de sometimiento",
        "inputs": [
            TABLES_DIR / "paper_tables" / "table1_data_sources.csv",
            FIGURES_DIR / "paper" / "fig01_study_area.png",
            FIGURES_DIR / "paper" / "fig04_robust_oni_lag_sensitivity.png",
            FIGURES_DIR / "paper" / "fig08_temporal_validation_summary.png",
        ],
        "outputs": [
            BASE_DIR / "submission_kit" / "README.md",
            BASE_DIR / "submission_kit" / "statements" / "data_availability.md",
            BASE_DIR / "submission_kit" / "checklists" / "submission_checklist.md",
        ],
    },
]


def sha256_file(path):
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_path(step):
    return CHECKPOINT_DIR / f".checkpoint_{step}.json"


def load_checkpoint(step):
    cp = checkpoint_path(step)
    if cp.exists():
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def save_checkpoint(step, data):
    cp = checkpoint_path(step)
    cp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print(f"  Checkpoint guardado: {cp.name}")


def code_hashes(step_info):
    """Hash the executable code that can change a step's result."""
    paths = [
        SCRIPTS_DIR / step_info["script"],
        SCRIPTS_DIR / "config.py",
        SCRIPTS_DIR / "article_pipeline_config.py",
    ]
    return {str(path): sha256_file(path) for path in paths if path.exists()}


def inputs_changed(step_info, checkpoint):
    if checkpoint is None:
        return True
    if checkpoint.get("checkpoint_schema") != 2:
        return True
    if checkpoint.get("code") != code_hashes(step_info):
        return True
    for path in step_info.get("inputs", []):
        if not path.exists():
            return True
        h = sha256_file(path)
        if h != checkpoint.get("inputs", {}).get(str(path)):
            return True
    return False


def outputs_valid(step_info, checkpoint):
    if checkpoint is None:
        return False
    outputs = step_info.get("outputs", [])
    # A step with no declared products cannot be proven current. Running it is
    # safer than silently accepting stale or deleted figures/tables.
    if not outputs:
        return False
    for path in outputs:
        if not path.exists():
            return False
        h = sha256_file(path)
        if h != checkpoint.get("outputs", {}).get(str(path)):
            return False
    return True


def run_step(step_info):
    step = step_info["step"]
    script = step_info["script"]
    desc = step_info["description"]

    print(f"\n{'='*60}")
    print(f"PASO {step}: {desc}")
    print(f"{'='*60}")

    checkpoint = load_checkpoint(step)

    if not FORCE and not inputs_changed(step_info, checkpoint) and outputs_valid(step_info, checkpoint):
        print(f"  >> Checkpoint valido. Outputs intactos. Omitiendo.")
        return True

    script_path = SCRIPTS_DIR / script
    if not script_path.exists():
        print(f"  ERROR: Script no encontrado: {script_path}")
        return False

    print(f"  Ejecutando: {script}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=False,
        text=True,
        cwd=SCRIPTS_DIR,
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"  ERROR: Script fallo con codigo {result.returncode}")
        print(f"  STDOUT: {result.stdout[-2000:] if result.stdout else ''}")
        print(f"  STDERR: {result.stderr[-2000:] if result.stderr else ''}")
        return False

    cp_data = {
        "checkpoint_schema": 2,
        "step": step,
        "script": script,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(elapsed, 1),
        "python": sys.version,
        "code": code_hashes(step_info),
        "inputs": {str(p): sha256_file(p) for p in step_info.get("inputs", [])},
        "outputs": {str(p): sha256_file(p) for p in step_info.get("outputs", [])},
    }
    save_checkpoint(step, cp_data)
    print(f"  Completado en {elapsed:.1f}s")
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline ENSO-Colombia")
    parser.add_argument("--steps", nargs="+", help="Pasos a ejecutar (ej: 03 04 06)")
    parser.add_argument("--force", action="store_true", help="Ignorar checkpoints")
    args = parser.parse_args()

    FORCE = args.force
    steps_filter = args.steps

    total_start = time.time()
    successes = 0
    failures = 0

    for step_info in PIPELINE:
        if steps_filter and step_info["step"] not in steps_filter:
            continue
        ok = run_step(step_info)
        if ok:
            successes += 1
        else:
            failures += 1

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETADO: {successes} exitosos, {failures} fallos")
    print(f"Tiempo total: {total_elapsed:.0f}s")
    print(f"{'='*60}")

    if failures > 0:
        sys.exit(1)


"""Article-specific pipeline definitions for the ENSO-Colombia project.

These lists reuse existing numbered scripts. They do not replace the master
pipeline; they organize the same products into two manuscript routes.
"""

from __future__ import annotations

ARTICLE_PIPELINES = {
    "article_1_hydroclimate": {
        "title": "Article 1 - Regional hydroclimate ENSO-precipitation",
        "question": (
            "How does monthly standardized precipitation-anomaly sensitivity to ENSO "
            "vary between the Colombian Andes and Orinoquia, and how much do "
            "multi-index and ERA5 predictors improve regional predictability?"
        ),
        "shared_core_steps": [
            "52",  # Clean reanalysis manifest
            "02",  # Regions
            "03",  # CHIRPS climatology/anomalies
            "04",  # ONI lags
        ],
        "main_steps": [
            "08",   # ERA5 regional predictors
            "08b",  # Refined humidity
            "09",   # Diagnostic correlations/statistics
            "12",   # CHIRPS vs IDEAM gridded validation
            "14",   # Refined seasonal/regional models
            "22",   # ENSO diversity indices
            "28",   # Integrated multi-index predictors
            "53",   # Robust lag-correlation inference
            "29",   # ONI-only vs multi-index walk-forward
            "54",   # Nested temporal validation
            "31",   # SHAP/multi-index interpretability
            "32",   # Regional seasonality
            "35",   # CHIRPS-IDEAM Hydrology validation metrics
            "47",   # IDEAM station cleaning
            "46",   # CHIRPS vs IDEAM station validation
            "49",   # IDEAM-CHIRPS anomaly composite
            "50",   # Seasonal climatology/anomaly maps
            "99",   # Final paper figures and tables
            "56",   # Refined geography figures
            "57",   # Final Article 1 tables, figures, and captions
            "58",   # Supplementary material and LaTeX supplement bridge
            "59",   # GitHub reproducibility package
            "60",   # Updated MDPI LaTeX manuscript
            "55",   # Submission package skeleton
        ],
        "supplement_steps": [
            "16",  # Subregionalization
            "17",  # Zonal models
            "25",  # Walk-forward all models
            "26",  # Residual diagnostics
            "34",  # Dry/normal/wet classification
            "38",  # Block CV temporal robustness
            "41",  # Model comparison tests
            "45",  # Formal residual diagnostics
            "48",  # MJO exploratory supplement
        ],
        "avoid_as_main": [
            "27", "30", "33", "36", "40", "43", "44",
        ],
        "notes": [
            "Multi-index belongs in Article 1 as the temporal/modeling extension of ONI.",
            "Topography should remain contextual here; do not frame it as a temporal predictor.",
            "MJO and classification remain supplementary only.",
        ],
    },
    "article_2_spatial_topography": {
        "title": "Article 2 - Spatial/topographic and interpretable ENSO sensitivity",
        "question": (
            "How does pixel-wise precipitation sensitivity to ENSO vary with elevation, "
            "slope, roughness, TPI, aspect, rainfall regime, and physiographic domain?"
        ),
        "shared_core_steps": [
            "02",  # Regions
            "03",  # CHIRPS climatology/anomalies
            "04",  # ONI lags and regional dataset
            "06",  # DEM
        ],
        "main_steps": [
            "11",  # Spatial climatologies and ENSO composites
            "13",  # Geofeatures/topographic derivatives
            "27",  # Spatial ENSO-topography sensitivity dataset
            "30",  # GAM spatial topography
            "36",  # GAM bootstrap CI
            "40",  # Moran/LISA spatial autocorrelation
            "50",  # Climatology/anomaly maps as shared spatial context
        ],
        "supplement_steps": [
            "21",  # Climate region clustering
            "33",  # Hydroclimatic sensitivity clustering
            "37",  # Bayesian hierarchical context
            "39",  # Causality diagnostics, if discussed carefully
            "42",  # Bayesian variable selection
            "43",  # Changepoints as robustness only
            "44",  # Extremes as exploratory only
        ],
        "avoid_as_main": [
            "25", "29", "31", "34", "38", "41", "48",
        ],
        "notes": [
            "Use ONI-centered spatial sensitivity for comparability.",
            "Validation CHIRPS-IDEAM should be summarized, not reproduced fully.",
            "Clusters are exploratory typologies, not definitive climate regions.",
        ],
    },
}


def steps_for(article_key: str, include_supplement: bool = False) -> list[str]:
    config = ARTICLE_PIPELINES[article_key]
    steps = list(config["shared_core_steps"]) + list(config["main_steps"])
    if include_supplement:
        steps += list(config["supplement_steps"])
    # Preserve order and remove duplicates.
    return list(dict.fromkeys(steps))

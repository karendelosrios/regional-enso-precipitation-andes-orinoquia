"""Build the updated MDPI Hydrology LaTeX manuscript for Article 1."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import BASE_DIR, FIGURES_DIR, TABLES_DIR

MANUSCRIPT_DIR = BASE_DIR / "hidrologia_paper_v2" / "manuscript"
FINAL_MANUSCRIPT_DIR = BASE_DIR / "hidrologia_paper_v2" / "final_submission_package" / "manuscript"
FIG_DIR = MANUSCRIPT_DIR / "figures"
FINAL_FIG_DIR = FINAL_MANUSCRIPT_DIR / "figures"
TEX_PATH = MANUSCRIPT_DIR / "enso_colombia_paper_hidrologia.tex"
UPDATED_TEX_PATH = MANUSCRIPT_DIR / "enso_colombia_paper_hidrologia_updated.tex"
DOCS = BASE_DIR / "docs"

MAIN_FIGURES = [
    ("fig01_study_area.png", "fig01_study_area.png"),
    ("fig02_ideam_station_network.png", "fig02_ideam_station_network.png"),
    ("fig03_ideam_station_agreement_summary.png", "fig03_ideam_station_agreement_summary.png"),
    ("fig04_standardized_anomaly_validation.png", "fig04_standardized_anomaly_validation.png"),
    ("fig05_spatial_climatology_enso_seasonal.png", "fig05_spatial_climatology_enso_seasonal.png"),
    ("fig06_regional_anomaly_timeseries.png", "fig06_regional_anomaly_timeseries.png"),
    ("fig07_seasonality_and_lag_correlation.png", "fig07_seasonality_and_lag_correlation.png"),
    ("fig08_model_comparison_unified.png", "fig08_model_comparison_unified.png"),
    ("fig09_seasonal_explainability.png", "fig09_seasonal_explainability.png"),
]


def latex_escape(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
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


def fmt_num(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "---"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return latex_escape(value)
    if np.isfinite(number) and abs(number) < 0.0005:
        number = 0.0
    if abs(number) >= 100:
        return f"{number:.0f}"
    return f"{number:.{digits}f}"


def table_from_df(
    df: pd.DataFrame,
    caption: str,
    label: str,
    columns: list[tuple[str, str, str]],
    size: str = r"\scriptsize",
) -> str:
    alignment = "".join(col[2] for col in columns)
    def header_cell(label: str) -> str:
        return label if ("\\" in label or "$" in label) else latex_escape(label)

    header = " & ".join(header_cell(col[1]) for col in columns) + r" \\"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for source, _, _ in columns:
            value = row[source]
            if isinstance(value, (int, float)) or pd.api.types.is_number(value):
                if source in {"Pixeles_CHIRPS", "Precip_media_anual_mm", "Elevacion_media_m", "best_lag_months", "n_months", "effective_n", "n_features", "n_predictors"}:
                    cells.append("---" if pd.isna(value) else f"{float(value):.0f}")
                else:
                    cells.append(fmt_num(value))
            else:
                cells.append(latex_escape(value))
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\caption{" + caption + r"}",
            r"\label{" + label + r"}",
            r"\resizebox{\textwidth}{!}{%",
            size,
            r"\begin{tabular}{" + alignment + r"}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )


def copy_main_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fig_dir in (FIG_DIR, FINAL_FIG_DIR):
        for stale in fig_dir.glob("*.png"):
            stale.unlink()
    for src_name, dst_name in MAIN_FIGURES:
        src = FIGURES_DIR / "paper" / src_name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, FIG_DIR / dst_name)
        shutil.copy2(src, FINAL_FIG_DIR / dst_name)


def build_tables() -> dict[str, str]:
    table_dir = TABLES_DIR / "paper_tables"
    t1 = pd.read_csv(table_dir / "table1_data_sources.csv").rename(
        columns={
            "Fuente": "Source",
            "Variable": "Variable",
            "Resolucion_espacial": "Spatial resolution",
            "Resolucion_temporal": "Temporal resolution",
            "Spatial_resolution": "Spatial resolution",
            "Temporal_resolution": "Temporal resolution",
            "Periodo": "Period",
            "Uso": "Use",
            "Limitaciones": "Limitations",
        }
    )
    t2 = pd.read_csv(table_dir / "table2_regional_characteristics.csv")
    t3 = pd.read_csv(table_dir / "table3_robust_oni_lag_sensitivity.csv")
    t4 = pd.read_csv(table_dir / "table4_temporal_validation_summary.csv")
    t5 = pd.read_csv(table_dir / "table5_interpretability_summary.csv")

    return {
        "table1": table_from_df(
            t1,
            "Data sources and analytical role in Article 1.",
            "tab-data-sources",
            [
                ("Source", "Source", "p{2.7cm}"),
                ("Variable", "Variable", "p{2.6cm}"),
                ("Spatial resolution", "Spatial res.", "p{2.2cm}"),
                ("Temporal resolution", "Temporal res.", "p{2.0cm}"),
                ("Period", "Period", "p{1.8cm}"),
                ("Use", "Use", "p{3.2cm}"),
                ("Limitations", "Limitations", "p{3.0cm}"),
            ],
        ),
        "table2": table_from_df(
            t2,
            "Regional characteristics of the Andes and Orinoquia domains.",
            "tab-regional-characteristics",
            [
                ("Region", "Region", "l"),
                ("Pixeles_CHIRPS", "CHIRPS pixels", "r"),
                ("Precip_media_anual_mm", "Annual precip. (mm)", "r"),
                ("Elevacion_media_m", "Mean elev. (m)", "r"),
                ("Pendiente_media_deg", "Slope (deg)", "r"),
                ("Rango_estacional_mm_mes", "Seasonal range (mm/month)", "r"),
                ("Anomalia_std", "Anomaly SD", "r"),
            ],
        ),
        "table3": table_from_df(
            t3,
            "Robust ONI lag sensitivity by region and season. The max-lag p-value accounts for selecting the strongest absolute association across lags 0--6.",
            "tab-robust-lag",
            [
                ("region", "Region", "l"),
                ("season", "Season", "l"),
                ("best_lag_months", "Best lag", "r"),
                ("pearson_r", "Pearson r", "r"),
                ("pearson_ci95_low", "CI low", "r"),
                ("pearson_ci95_high", "CI high", "r"),
                ("spearman_r", "Spearman r", "r"),
                ("n_months", "Months", "r"),
                ("effective_n", "Eff. n (months)", "r"),
                ("p_max_abs_lag", "p max-lag", "r"),
                ("q_best_lag_fdr", "q FDR", "r"),
            ],
        ),
        "table4": table_from_df(
            t4,
            "Temporal validation summary for selected diagnostic models under the fixed 1981--2010 training and 2011--2026 testing split.",
            "tab-temporal-validation",
            [
                ("region", "Region", "l"),
                ("predictor_set_label", "Predictor set", "l"),
                ("selected_model", "Model", "l"),
                ("R2", "$R^2$", "r"),
                ("RMSE", "RMSE", "r"),
                ("MAE", "MAE", "r"),
                ("Pearson", "Pearson", "r"),
                ("Spearman", "Spearman", "r"),
                ("n_features", "Features", "r"),
            ],
        ),
        "table5": table_from_df(
            t5,
            "Physical predictor-family contribution summary from the main interpretable model outputs.",
            "tab-interpretability",
            [
                ("region", "Region", "l"),
                ("predictor_family", "Family", "l"),
                ("n_predictors", "n", "r"),
                ("sum_abs_contribution", "Sum abs. contribution", "r"),
                ("strongest_predictor", "Strongest predictor", "l"),
                ("strongest_coefficient", "Coefficient", "r"),
            ],
        ),
    }


def build_tex(tables: dict[str, str]) -> str:
    return rf"""%=================================================================
\documentclass[hydrology,article,submit,pdftex,moreauthors]{{Definitions/mdpi}}

%=================================================================
\firstpage{{1}}
\makeatletter
\setcounter{{page}}{{\@firstpage}}
\makeatother
\pubvolume{{1}}
\issuenum{{1}}
\articlenumber{{0}}
\pubyear{{2026}}
\copyrightyear{{2026}}
\datereceived{{ }}
\daterevised{{ }}
\dateaccepted{{ }}
\datepublished{{ }}

%=================================================================
\Title{{Regional Hydroclimatic Sensitivity of Monthly Precipitation Anomalies to ENSO in the Colombian Andes and Orinoquia: CHIRPS Evaluation and Physically Interpretable Modeling}}

\newcommand{{\orcidauthorA}}{{0009-0001-3502-3814}}
\newcommand{{\orcidauthorB}}{{0009-0000-8466-360X}}
\newcommand{{\orcidauthorC}}{{0000-0003-2632-6976}}

\Author{{Karen~De~los~R\'{{i}}os$^{{1,*}}$\orcidA{{}}, Jonathan~R.~Torres-Castillo$^{{2}}$, Wendy~J.~Rinc\'{{o}}n-Mej\'{{i}}a$^{{3}}$\orcidB{{}}, Edwin~R.~Celis-Montealegre$^{{4}}$ and Anela~Johana~Ria\~{{n}}o-Rivera$^{{1}}$\orcidC{{}}}}

\AuthorNames{{Karen De los R\'{{i}}os, Jonathan R. Torres-Castillo, Wendy J. Rinc\'{{o}}n-Mej\'{{i}}a, Edwin R. Celis-Montealegre and Anela Johana Ria\~{{n}}o-Rivera}}

\address{{%
$^{{1}}$ \quad Department of Physics, Faculty of Sciences, Pontificia Universidad Javeriana, Bogot\'{{a}}, Colombia\\
$^{{2}}$ \quad Systems Engineering Program, Faculty of Engineering, Universidad Distrital Francisco Jos\'{{e}} de Caldas, Bogot\'{{a}}, Colombia\\
$^{{3}}$ \quad Department of Biology, Faculty of Sciences, Universidad Nacional de Colombia, Bogot\'{{a}}, Colombia\\
$^{{4}}$ \quad Department of Mathematics, Faculty of Sciences, Universidad Nacional de Colombia, Bogot\'{{a}}, Colombia}}

\corres{{Correspondence: gaitand-karen@javeriana.edu.co}}

\abstract{{The El Ni\~{{n}}o--Southern Oscillation (ENSO) modulates tropical South American rainfall, but its Colombian expression is filtered by terrain, rainfall regime, moisture pathways, and atmospheric state. We quantify ENSO-related sensitivity of standardized precipitation anomalies in the Colombian Andes and Orinoquia using Climate Hazards Group InfraRed Precipitation with Station data (CHIRPS v2.0; 1981--2026), station records from Colombia's Institute of Hydrology, Meteorology and Environmental Studies (IDEAM), ERA5 predictors, and 1981--2010 climatologies. CHIRPS reproduced station-derived standardized anomalies ($r=0.94$ in the Andes; $r=0.91$ in Orinoquia), supporting regional anomaly analysis while retaining cautious comparison framing. Lagged associations with the Oceanic Ni\~{{n}}o Index (ONI) were evaluated for lags 0--6 months using effective degrees of freedom, block-bootstrap confidence intervals, and maximum-lag tests. ENSO sensitivity was stronger and more coherent in the Andes: annual lag-1 ONI--precipitation correlation was $-0.374$, with marked December--February and June--August responses. Orinoquia showed weaker annual sensitivity and a season-specific September--November response. Temporally validated diagnostic models showed moderate skill gains from physically interpretable climate-index and reanalysis predictors in the Andes. ENSO-related Colombian precipitation sensitivity is heterogeneous, lagged, and physically mediated rather than spatially uniform.}}

\keyword{{ENSO; CHIRPS; IDEAM; Colombia; Andes; Orinoquia; precipitation anomalies; interpretable statistical modeling; hydroclimate sensitivity}}

%=================================================================
\begin{{document}}

\section{{Introduction}}

The El Ni\~{{n}}o--Southern Oscillation (ENSO) is a major source of interannual rainfall variability across tropical South America, including Colombia, where it affects precipitation, streamflow, soil moisture, drought risk, flood risk, ecosystems, hydropower, and agricultural planning~\cite{{poveda2001,poveda2001seasonality,poveda2006,poveda2011,poveda2020,cai2020}}. Its hydroclimatic expression, however, is not spatially uniform. Colombian precipitation emerges from the interaction of remote Pacific forcing with topography, moisture availability, atmospheric stability, low-level circulation, convective organization, and seasonal migration of tropical convergence zones~\cite{{urrea2019,diaz2022,espinoza2020,hoyos2018,hernandezdeckers2022}}. ENSO is therefore best treated here as a large-scale forcing that can modulate convection-favorable environments, not as a direct or exclusive cause of monthly rainfall anomalies.

The Colombian Andes and Orinoquia provide a clear regional contrast for testing this problem. The Andes combine steep terrain, inter-Andean valleys, elevation-dependent climate gradients, and orographic modulation of moisture transported from the tropical Pacific, Amazon basin, and Caribbean. Orinoquia is a lower-elevation eastern lowland domain with a stronger unimodal rainfall regime, savanna ecosystems, continental moisture recycling, Atlantic/Amazonian moisture pathways, and regional circulation controls~\cite{{hoyos2018,fernandes2020,mesa2021,ruizvasquez2024,vargaspineda2025}}. These differences motivate an analysis that moves beyond national-average ENSO statements and asks whether the same large-scale sea surface temperature (SST) forcing is expressed through different monthly precipitation-anomaly pathways.

Previous studies have documented ENSO--precipitation relationships in Colombia and the tropical Andes~\cite{{poveda2001,poveda2011,poveda2020,diaz2022,vega2024}}, but four issues remain central for a publication-grade regional diagnosis. First, broad Colombia-wide or Andean statements can obscure contrasts between complex terrain and eastern lowland hydroclimates. Second, satellite-gauge products such as Climate Hazards Group InfraRed Precipitation with Station data (CHIRPS) must be evaluated against national observations while acknowledging that station records may not be fully independent of gridded-product calibration sources~\cite{{funk2015,dinku2018,urrea2016,rivera2018,arregoces2023,cepeda2022,lopezbermeo2022,arechua2025,funk2026}}. Third, lagged ENSO correlations require explicit treatment of autocorrelation and lag selection. Finally, predictive models can help identify whether atmospheric-state variables add physically interpretable information beyond the Oceanic Ni\~{{n}}o Index (ONI), but they should be framed as diagnostic tools rather than causal or operational forecasting systems~\cite{{yang2024}}.

This study addresses these issues with a reproducible, hydroclimate-first workflow. The central question is: how does monthly standardized precipitation-anomaly sensitivity to ENSO differ between the Colombian Andes and Orinoquia, and to what extent do physically interpretable atmospheric and climate-index predictors clarify that regional contrast? We test three linked hypotheses: (i) ENSO-related sensitivity is stronger and more coherent in the Andes than in Orinoquia; (ii) the dominant ONI lag associations remain robust after accounting for serial dependence and lag search; and (iii) European Centre for Medium-Range Weather Forecasts fifth-generation reanalysis (ERA5) and climate-index predictors add measurable diagnostic information without supporting causal or operational-forecast claims. Together, these tests determine whether ENSO-related Colombian precipitation sensitivity is regionally heterogeneous, temporally lagged, and physically interpretable rather than spatially uniform.

\section{{Materials and Methods}}

\subsection{{Regional domains}}

The analysis focuses on the Colombian Andes and Orinoquia, two domains that differ in physiography, rainfall regime, and likely pathways of ENSO influence (Figure~\ref{{fig-study-area}}). Regional polygons were constructed by dissolving IGAC departmental boundaries into two analysis domains: Antioquia, Boyaca, Caldas, Cauca, Cundinamarca, Huila, Narino, Norte de Santander, Quindio, Risaralda, Santander, Tolima, and Valle del Cauca for the Andes; and Arauca, Casanare, Meta, and Vichada for Orinoquia. The polygons were used to aggregate CHIRPS precipitation and ERA5 atmospheric variables into monthly regional series. This regional aggregation is intentionally diagnostic: it tests whether two broad hydroclimatic settings respond differently before moving to finer subregional or topography-aware analyses.

The Andes domain contains 615 CHIRPS pixels, mean annual precipitation of 2537 mm, mean elevation of 1385 m, and mean slope of 10.7 degrees (Table~\ref{{tab-regional-characteristics}}). Its precipitation regime reflects orographic lifting, inter-Andean valley structure, and seasonal shifts in tropical moisture convergence. Orinoquia contains 513 CHIRPS pixels, mean annual precipitation of 2620 mm, mean elevation of 268 m, and mean slope of 1.8 degrees. Its larger seasonal range in monthly precipitation is consistent with a stronger lowland seasonal cycle and a rainfall regime more closely tied to continental moisture transport and regional circulation.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\textwidth]{{figures/fig01_study_area.png}}
\caption{{Study area, regional domains, and hydroclimatic context. CHIRPS 1981--2010 annual precipitation climatology is shown only as environmental context for the Andes and Orinoquia analysis polygons; IDEAM stations are introduced separately in Figure~\ref{{fig-ideam-network}}.}}
\label{{fig-study-area}}
\end{{figure}}

{tables["table2"]}

\subsection{{Precipitation data and IDEAM comparison}}

CHIRPS v2.0 monthly precipitation totals were used as the gridded precipitation backbone because the product provides long-term, spatially continuous coverage at approximately 0.05 degrees from 1981 onward~\cite{{funk2015}}. CHIRPS was used to compute monthly climatology, standardized anomalies, spatial composites, and regional time series. IDEAM station records and an IDEAM-associated gridded product were used to evaluate whether CHIRPS was consistent enough for regional hydroclimatic analysis.

We deliberately refer to this step as a CHIRPS--IDEAM comparison or evaluation rather than strict independent validation. If IDEAM stations contributed directly or indirectly to products used in CHIRPS calibration or gauge adjustment, station-pixel agreement may overstate fully independent performance. This limitation does not invalidate CHIRPS for regional anomaly analysis, but it requires cautious wording and transparent reporting.

\subsection{{ENSO, ERA5, and climate-index predictors}}

ONI was the main ENSO index. Monthly ONI values and lags from 0 to 6 months were joined to the regional precipitation-anomaly dataset. ENSO phase composites used the conventional ONI threshold of at least 0.5 $^\circ$C for El Ni\~{{n}}o months, at most -0.5 $^\circ$C for La Ni\~{{n}}a months, and intermediate values for Neutral months. ERA5 predictors included regional monthly temperature, dew-point temperature, wind components, pressure, and derived humidity variables~\cite{{hersbach2020}}. Additional climate indices were incorporated as predictive support to evaluate whether broader climate information improved regional model skill beyond ONI alone~\cite{{capotondi2015,timmermann2018,cai2020}}. ONI remains the primary ENSO variable for the main inference.

{tables["table1"]}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\textwidth]{{figures/fig02_ideam_station_network.png}}
\caption{{IDEAM station-pixel comparison framework. Station locations are shown over a neutral Colombia basemap and colored by the mean monthly difference between the corresponding CHIRPS pixel and the IDEAM station record (CHIRPS minus IDEAM). Positive values indicate wetter CHIRPS estimates, whereas negative values indicate drier CHIRPS estimates. Regional station-pixel agreement is summarized separately in Figure~\ref{{fig-station-agreement}}.}}
\label{{fig-ideam-network}}
\end{{figure}}

\subsection{{Monthly climatology and standardized precipitation anomalies}}

Monthly CHIRPS precipitation was converted into standardized anomalies using a 1981--2010 climatological baseline. For each grid cell and calendar month, the mean and standard deviation were computed over the baseline period. Standardized anomalies were then calculated as:

\begin{{equation}}
z(t,m)=\frac{{P(t,m)-\mu_m}}{{\sigma_m}},
\label{{eq-zscore}}
\end{{equation}}

where $P$ is monthly precipitation, $t$ is time, $m$ is calendar month, and $\mu_m$ and $\sigma_m$ are the baseline monthly mean and standard deviation. Grid cells with near-zero baseline monthly standard deviation were guarded against numerical instability before standardization. Regional standardized anomaly series were obtained as the arithmetic mean of clipped CHIRPS grid-cell anomalies within each regional polygon.

\subsection{{CHIRPS--IDEAM comparison}}

CHIRPS was evaluated against IDEAM-associated gridded and station records. For the gridded comparison, CHIRPS standardized anomalies were converted back to precipitation units using the CHIRPS climatological mean and standard deviation and compared with the IDEAM-associated gridded reference over overlapping months. For the station-pixel comparison, IDEAM monthly station precipitation was paired with the corresponding CHIRPS pixel and summarized by region. The main text emphasizes correlation, bias, and error magnitude; extended metrics are retained in the supplementary material.

\subsection{{Robust ENSO lag-correlation inference}}

ENSO sensitivity was quantified using correlations between monthly standardized precipitation anomalies and ONI lags from 0 to 6 months. Pearson and Spearman correlations were computed for annual and seasonal subsets (DJF, MAM, JJA, SON). Because monthly time series and ONI are autocorrelated, Pearson significance was adjusted using effective sample size. Twelve-month block-bootstrap confidence intervals characterized uncertainty in correlation estimates. To account for lag selection, the analysis used a circular-shift maximum-absolute-lag test with 1000 permutations: within each region and season, the statistic of interest was the largest absolute correlation among ONI lags 0--6. False-discovery-rate summaries were computed for explicit region--season--lag hypothesis families~\cite{{benjamini1995}}.

\subsection{{Seasonal hydroclimatic composites}}

Seasonal spatial context was evaluated in two steps. First, DJF, MAM, JJA, and SON CHIRPS climatological precipitation fields were computed from the 1981--2010 monthly baseline to define the background hydroclimatic regimes. Second, seasonal standardized-anomaly composites were computed for El Ni\~{{n}}o, Neutral, and La Ni\~{{n}}a months. Neutral conditions were retained as a hydroclimatic baseline, not merely as a residual category, because they help distinguish ENSO-related organization from the background seasonal anomaly structure.

\subsection{{Interpretable predictive modeling}}

Predictive models were used as diagnostic tests of whether physically interpretable predictors add information beyond ONI alone. Three predictor sets were compared: ONI-only, ONI plus ERA5, and climate indices plus ERA5. A zero-anomaly baseline anchored skill estimates. Linear regression, Ridge, and ElasticNet were treated as the primary interpretable model families~\cite{{zou2005}}; generalized additive and tree-based models were retained as supporting sensitivity analyses rather than as the main scientific claim~\cite{{wood2017,breiman2001,chen2016}}. Hyperparameters were selected only within the training period using time-series cross-validation. Performance was assessed using a fixed temporal split, with 1981--2010 used for training and 2011--2026 used for out-of-sample testing, and with nested expanding-window summaries used to evaluate temporal stability.

\subsection{{Interpretability and physical contribution}}

Predictor contributions were summarized by physically meaningful families: ENSO, humidity, temperature, circulation, and pressure. Coefficients and global interpretability summaries were used to compare regional predictor signatures. These analyses describe predictive contribution, not physical causality. SHAP-style outputs were retained as supporting material rather than as a central modeling result~\cite{{lundberg2017}}.

\subsection{{Computational implementation and reproducibility}}

All analyses were implemented in Python 3.14.4. Core processing used NumPy 2.4.4, pandas 3.0.2, xarray 2026.4.0, GeoPandas 1.1.3, scikit-learn 1.8.0, and Matplotlib 3.10.9. The workflow is organized as versioned scripts in the project \texttt{{scripts}} directory; selected scripts, derived datasets, figures, tables, and reproducibility instructions are provided in the GitHub reproduction package described in the Data Availability Statement. Large raw files and restricted station products are not redistributed, but the analysis can be rebuilt from the documented data sources and scripts.

\section{{Results}}

\subsection{{CHIRPS supports regional anomaly analysis after IDEAM comparison}}

The station-pixel comparison indicates that CHIRPS captures monthly precipitation variability sufficiently for regional hydroclimatic diagnosis, although the evidence is treated as agreement rather than strict independent validation. Andes has dense station coverage, with 2034 stations and 665,839 monthly station-pixel pairs, and a median station-pixel correlation of 0.814. Orinoquia has a much sparser observational network, with 153 stations and 56,318 pairs, but the monthly station-pixel correlation remains high (median $r=0.879$). The result is stable to minimum-record-length thresholds from 36 to 240 months: median correlations remain near 0.81 in Andes and 0.88 in Orinoquia, while median RMSE remains close to 60--61 mm month$^{-1}$ and 79--81 mm month$^{-1}$, respectively. Seasonal station-pixel correlations remain positive in all regional seasons, but Orinoquia wet-season errors are larger, reinforcing the need for cautious interpretation where station density is low and rainfall totals are high.

The standardized-anomaly comparison is the more important test for the ENSO workflow because it evaluates the response variable used throughout the paper. Monthly regional station-derived anomalies are strongly consistent with CHIRPS nearest-pixel anomalies: Andes has $r=0.944$ and Orinoquia has $r=0.908$. This agreement supports CHIRPS-based regional anomaly analysis, while the comparison is still framed cautiously because full station independence from CHIRPS/GPCC calibration pathways cannot be assumed.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.74\textwidth]{{figures/fig03_ideam_station_agreement_summary.png}}
\caption{{Regional station-pixel agreement between IDEAM monthly precipitation and the corresponding CHIRPS pixels. Station-level Pearson correlations and monthly RMSE distributions are summarized for stations with at least 60 paired months. The figure complements the spatial bias pattern in Figure~\ref{{fig-ideam-network}} by summarizing regional agreement and error magnitude.}}
\label{{fig-station-agreement}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/fig04_standardized_anomaly_validation.png}}
\caption{{Evaluation of standardized precipitation anomalies. Twelve-month running regional anomalies derived from IDEAM stations are compared with CHIRPS nearest-pixel anomalies. This minimalist check supports the response variable before it is used in the ENSO sensitivity workflow and complements the station-level agreement summarized in Figure~\ref{{fig-station-agreement}}.}}
\label{{fig-anomaly-validation}}
\end{{figure}}

\subsection{{ENSO-related anomaly organization is stronger in the Andes}}

Seasonal climatology provides the hydroclimatic baseline for interpreting ENSO sensitivity (Figure~\ref{{fig-seasonal-spatial}}). The Andes retain a more spatially heterogeneous rainfall regime, with wet-season maxima shaped by topography and inter-Andean gradients, whereas Orinoquia expresses a stronger lowland seasonal cycle with much drier DJF conditions and wetter MAM--JJA rainfall. Against this background, the phase composites indicate a coherent Andean tendency toward negative precipitation anomalies during El Ni\~{{n}}o and positive anomalies during La Ni\~{{n}}a. The regional mean El Ni\~{{n}}o minus La Ni\~{{n}}a differences are largest in JJA ($-0.970z$) and DJF ($-0.818z$), with weaker but still negative contrasts in MAM ($-0.392z$) and SON ($-0.378z$). This seasonal structure is consistent with an ENSO influence that is expressed through thermodynamic and circulation conditions favorable or unfavorable to organized monthly rainfall anomalies over complex terrain.

Orinoquia has weaker and more season-dependent ENSO composite contrasts. DJF ($-0.321z$) and SON ($-0.203z$) retain negative El Ni\~{{n}}o minus La Ni\~{{n}}a differences, whereas MAM is near zero ($-0.028z$) and JJA is slightly positive ($0.074z$). The contrast suggests that Orinoquia monthly rainfall anomalies are less directly organized by ONI phase and are more likely mediated by lowland seasonal dynamics, regional moisture transport, and circulation features not fully represented by a single Pacific SST index.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/fig05_spatial_climatology_enso_seasonal.png}}
\caption{{Seasonal rainfall climatology and ENSO phase anomalies. The first column shows CHIRPS 1981--2010 mean seasonal precipitation, while the remaining columns show standardized-anomaly composites for El Ni\~{{n}}o, Neutral, and La Ni\~{{n}}a months. Andes and Orinoquia polygons are overlaid to connect the background rainfall regimes with the regional ENSO sensitivity analysis.}}
\label{{fig-seasonal-spatial}}
\end{{figure}}

\subsection{{Regional standardized anomalies define the hydroclimatic response}}

The regional standardized anomaly series define a common response scale for the two domains (Figure~\ref{{fig-regional-anomalies}}). Large ENSO episodes align more consistently with sustained Andean anomaly excursions than with Orinoquia anomalies, where high-frequency variability and season-specific behavior are more apparent. The 1981--2010 period defines the climatological baseline and model-training interval, while 2011--2026 is reserved for temporal testing.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/fig06_regional_anomaly_timeseries.png}}
\caption{{Regional standardized precipitation anomalies and ENSO phase context. Monthly CHIRPS-derived standardized anomalies for Andes and Orinoquia are shown with three-month running means and ONI phase shading. The vertical dashed line marks the fixed temporal validation split between the 1981--2010 training/baseline period and the 2011--2026 test period.}}
\label{{fig-regional-anomalies}}
\end{{figure}}

\subsection{{Robust ONI lag sensitivity is stronger in Andes}}

Robust lag inference confirms that the Andean ENSO signal is negative, lagged, and seasonally organized (Table~\ref{{tab-robust-lag}}, Figure~\ref{{fig-season-lag}}). Annually, Andes has a best lag of 1 month ($r=-0.374$; 95\% block-bootstrap CI: $-0.457$ to $-0.295$; maximum-lag $p=0.001$). DJF and JJA are the clearest seasonal expressions, with DJF peaking at lag 2 ($r=-0.506$) and JJA at lag 1 ($r=-0.501$). SON is also robust at lag 4 ($r=-0.348$), whereas MAM is weaker and does not pass the same maximum-lag threshold.

Orinoquia correlations are consistently weaker. The annual best-lag association is small ($r=-0.113$ at lag 1), and the clearest seasonal signal occurs in SON (lag 4, $r=-0.241$). DJF is weak, while MAM and JJA do not show robust ONI sensitivity under the maximum-lag test. The regional contrast therefore persists after accounting for autocorrelation and the search across lags.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/fig07_seasonality_and_lag_correlation.png}}
\caption{{Monthly CHIRPS climatology and robust ONI lag correlations by region. Panel (a) summarizes the contrasting seasonal rainfall regimes of Andes and Orinoquia for the 1981--2010 baseline. Panels (b,c) report Pearson correlations between ONI lags 0--6 months and regional standardized precipitation anomalies by season. Grey cells denote associations that do not pass the effective-degree-of-freedom test ($p_\mathrm{{eff}}\geq0.05$), and numerical labels are shown for $|r|\geq0.15$. The pattern supports a stronger and more seasonally organized negative ENSO sensitivity in Andes than in Orinoquia.}}
\label{{fig-season-lag}}
\end{{figure}}

In Table~\ref{{tab-robust-lag}}, the effective sample size is expressed as equivalent independent monthly paired observations after autocorrelation adjustment; it is not a count of years, pixels, or stations. Values can approach the number of available months when the precipitation anomaly series has weak or negative lag-1 autocorrelation.

{tables["table3"]}

\subsection{{Temporal diagnostic gain depends on ENSO sensitivity and regional mediation}}

Relating seasonal ONI sensitivity to the change in walk-forward skill clarifies how the diagnostic models support the hydroclimatic interpretation (Figure~\ref{{fig-model-comparison}}). In Andes, JJA combines strong ONI--precipitation sensitivity with the largest positive gain from the physically informed predictor set ($\Delta R^2\approx+0.10$), whereas DJF has similarly strong ONI sensitivity but little additional gain. This contrast suggests that the expanded atmospheric predictors do not simply amplify ENSO information; they add value mainly when regional atmospheric-state mediation contributes information beyond ONI alone.

In Orinoquia, the positive gains in MAM and JJA occur despite weak ONI sensitivity and low absolute skill, while DJF and SON degrade relative to ONI-only. This reinforces the interpretation that Orinoquia precipitation anomalies are not well summarized by a single Pacific index and that additional predictors provide only partial, season-specific diagnostic support. The model comparison therefore remains conservative: it helps interpret regional hydroclimatic pathways but does not constitute an operational forecasting framework.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/fig08_model_comparison_unified.png}}
\caption{{Relationship between robust ENSO sensitivity and seasonal diagnostic gain. The horizontal axis shows the strongest absolute ONI--precipitation correlation across lags 0--6 months from the robust lag analysis, while the vertical axis shows the change in walk-forward $R^2$ when moving from ONI-only to the expanded climate-index plus ERA5 predictor set. Point size scales with the expanded-set $R^2$, so larger symbols indicate seasons with greater absolute diagnostic skill. The synthesis shows that physically informed predictors add value only in selected seasons and that gain is not a simple function of ONI sensitivity alone.}}
\label{{fig-model-comparison}}
\end{{figure}}

{tables["table4"]}

\subsection{{Physical predictor families support regional hydroclimatic mediation}}

The physical-family synthesis links the temporal model results to interpretable hydroclimatic pathways (Figure~\ref{{fig-physical-interpretability}}). In the Andes, humidity and temperature terms carry the largest aggregate standardized contributions (0.347 and 0.321, respectively), while ENSO, pressure, and circulation terms remain non-negligible. This structure is consistent with a response in which remote Pacific forcing is expressed through regional atmospheric states that condition convection and orographic rainfall. Orinoquia shows smaller and more evenly distributed contributions, with temperature (0.132), humidity (0.127), pressure (0.092), circulation (0.072), and ENSO (0.065) all contributing modestly. This diffuse pattern reinforces the inference that monthly lowland precipitation anomalies are less coherently summarized by ONI and more seasonally mediated by lowland moisture and circulation conditions.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/fig09_seasonal_explainability.png}}
\caption{{Physical interpretability synthesis of the regional diagnostic models. Panel (a) compares summed absolute standardized contributions by predictor family for Andes and Orinoquia. Panels (b,c) show the strongest signed predictor within each family for each region using a common coefficient scale, allowing direct comparison of regional effect magnitudes. Positive and negative coefficients indicate the direction of predictive association in the fitted diagnostic model, not causal effects. Exact coefficient values and extended SHAP-style outputs are retained in the supplementary material and reproducible outputs.}}
\label{{fig-physical-interpretability}}
\end{{figure}}

Detailed MAE, RMSE, $R^2$, correlation, residual diagnostics, and SHAP-style summaries are retained in the supplementary material and reproducible outputs. In the main text, model results support one conservative claim: physically meaningful atmospheric and climate-index predictors improve moderate diagnostic skill in selected seasons, but they do not constitute an operational forecasting system.

\section{{Discussion}}

\subsection{{Regional ENSO sensitivity is hydroclimatically conditioned}}

The main implication is not simply that one region has a larger correlation than another, but that the same Pacific forcing is expressed through different hydroclimatic settings. The Andes show a coherent negative monthly precipitation-anomaly response across spatial composites, regional time series, robust lag inference, and diagnostic modeling, whereas Orinoquia shows weaker and more season-specific organization. This contrast supports the central premise that ENSO teleconnection strength in Colombia is mediated by rainfall regime, terrain, and atmospheric state rather than being spatially uniform.

For the Andes, this interpretation is physically plausible. ENSO can modify the thermodynamic and circulation environment in which orographic rainfall develops, including moisture availability, lower-tropospheric temperature, pressure gradients, and wind direction. Hern{{\'a}}ndez-Deckers~\cite{{hernandezdeckers2022}} showed that El Ni\~{{n}}o conditions over northwestern South America are associated with reduced deep convective activity, diminished vertical mass flux, and a shallower level of neutral buoyancy. Local observational analyses also link tropical high-elevation storms to water-vapor and stability conditions~\cite{{casallas2023}}. The present monthly regional analysis cannot resolve storm-scale causality, but the co-occurrence of robust ONI sensitivity with humidity, temperature, pressure, circulation, and ENSO predictor contributions is consistent with a hydroclimatic mediation pathway rather than a purely statistical association.

\subsection{{Orinoquia response is weaker and more season-specific}}

Orinoquia's weaker ONI sensitivity should not be interpreted as climatic insensitivity. Rather, its monthly regional mean response appears more season-specific and more strongly mediated by processes not fully represented by a single Pacific SST index. The lowland rainfall regime is shaped by continental moisture recycling, Atlantic and Amazonian moisture sources, low-level wind fields, land-atmosphere coupling, and tropical circulation features that may modulate or obscure the ENSO signal at monthly regional scale.

This interpretation is consistent with work on regional moisture transport and lowland hydroclimate in northern South America~\cite{{hoyos2018,fernandes2020,ruizvasquez2024,vargaspineda2025}}. In this setting, convection may be governed by multiple distributed controls rather than by a dominant remote-Pacific signal, and wet-season variability may be partly decoupled from monthly ONI anomalies. Regional averaging may also mask foothill-lowland gradients or subregional circulation responses within Orinoquia, which motivates future analyses at subregional or pixel scales.

\subsection{{Interpretable modeling clarifies mediation without implying causality}}

The modeling results add scientific value only insofar as they help interpret the hydroclimatic contrast. In the Andes, moving from ONI-only predictors to physically informed atmospheric and climate-index predictors increases moderate diagnostic skill and the physical-family synthesis identifies humidity and temperature as dominant predictive contributors (Figure~\ref{{fig-physical-interpretability}}). In Orinoquia, weaker skill and more evenly distributed contributions reinforce the idea of a diffuse, season-dependent hydroclimatic response. The appropriate framing is restrained: these models are interpretable statistical diagnostics, not operational forecasts. Operational prediction would require real-time data availability, forecast initialization, prospective verification, and explicit lead-time design. The contribution here is to identify regional hydroclimatic sensitivity and physically plausible predictive pathways.

\subsection{{CHIRPS--IDEAM agreement supports regional analysis with caution}}

The CHIRPS--IDEAM comparison supports the use of CHIRPS for regional anomaly analysis. Both gridded and station-pixel comparisons indicate strong agreement at the monthly scale. However, this evidence should not be overstated as fully independent validation. If IDEAM station data or related products influenced CHIRPS calibration or gauge adjustment, agreement metrics may be partly optimistic. The appropriate conclusion is that CHIRPS is consistent with IDEAM references for the scale and purpose of this study, not that CHIRPS has been independently validated in a strict statistical sense.

\subsection{{Limitations and future work}}

Several limitations temper the interpretation. Regional averaging simplifies heterogeneous hydroclimatic domains, especially in the Andes, where elevation, aspect, valley geometry, and regional circulation can produce different ENSO responses. CHIRPS--IDEAM comparisons may not be strictly independent if station information contributed to gridded products. Lagged ENSO analysis is partly exploratory; effective sample size, block bootstrap, maximum-lag tests, and FDR summaries reduce but do not eliminate this uncertainty. Monthly CHIRPS and ERA5 predictors cannot resolve daily extremes, individual convective cells, storm organization, diurnal-cycle processes, cloud microphysics, convective available potential energy, convective inhibition, vertical wind shear, or mesoscale convergence~\cite{{hernandezdeckers2022}}. Convection is therefore interpreted here at the hydroclimatic scale, as part of the pathway through which ENSO-related anomalies in moisture, temperature, and circulation are expressed in regional precipitation. Model coefficients and SHAP-style outputs describe predictive contribution rather than physical causality.

Future work should examine elevation-dependent and subregional ENSO sensitivity, especially within the Andes, and should test whether elevation, slope, roughness, foothill-lowland transitions, and physiographic setting modulate ENSO sensitivity. Additional work should evaluate daily extremes, hydrological impacts, and more explicit atmospheric circulation diagnostics. Those extensions are natural targets for spatial/topographic and process-oriented analyses beyond the regional framework developed here.

\section{{Conclusions}}

This study shows that ENSO-related monthly precipitation anomalies in Colombia are regionally heterogeneous rather than spatially uniform. Using CHIRPS anomalies evaluated against IDEAM references, robust lag inference, and physically interpretable diagnostic models, we found a stronger, negative, and more seasonally coherent ENSO signal in the Andes than in Orinoquia, especially during DJF and JJA. The weaker Orinoquia response is consistent with a lowland rainfall regime more strongly shaped by regional moisture pathways, continental circulation, and seasonal convection than by a single Pacific SST index. CHIRPS provides a suitable basis for regional anomaly analysis when compared cautiously with IDEAM observations, although this comparison should not be framed as strict independent validation unless product independence is documented. Physically informed predictors add moderate diagnostic skill mainly in the Andes and identify humidity, temperature, pressure, and circulation as plausible atmospheric pathways. Overall, the results support a hydroclimatic interpretation in which ENSO sensitivity is filtered by terrain, rainfall regime, and atmospheric state; the modeling evidence is diagnostic and predictive, not causal or operational.

\section*{{Supplementary Materials}}

The following supporting information accompanies the manuscript in the supplementary file \path{{article1_supplementary_materials.tex}} and associated files: Figures S1--S3 and Tables S1--S4, CHIRPS--IDEAM station and gridded comparison details; Figures S4--S5 and Tables S5--S6, seasonal climatology and robust lag-inference diagnostics; Figures S6--S8 and Tables S7--S9, rolling validation and residual diagnostics; Figures S9--S12 and Tables S10--S13, supplementary classification, extreme-event, and interpretability outputs; Figures S13--S16 and Tables S14--S20, exploratory MJO, spatial/topographic, changepoint, and causal-diagnostic analyses retained only as supporting material. These supplementary analyses document robustness and scope boundaries but do not alter the main inferential claims.

\section*{{Author Contributions}}

Conceptualization, K.D.L.R.; methodology, K.D.L.R., E.R.C.M. and A.J.R.R.; software, K.D.L.R. and J.R.T.C.; validation, K.D.L.R., W.J.R.M., E.R.C.M. and A.J.R.R.; formal analysis, K.D.L.R. and E.R.C.M.; investigation, K.D.L.R.; data curation, K.D.L.R. and W.J.R.M.; writing---original draft preparation, K.D.L.R.; writing---review and editing, K.D.L.R., J.R.T.C., W.J.R.M., E.R.C.M. and A.J.R.R.; visualization, K.D.L.R.; project administration, K.D.L.R. All authors have read and agreed to the published version of the manuscript.

\section*{{Funding}}

This research received no external funding.

\section*{{Data Availability Statement}}

CHIRPS v2.0 monthly precipitation data are publicly available from the Climate Hazards Group (\url{{https://data.chc.ucsb.edu/products/CHIRPS-2.0/}}). ERA5 reanalysis data are available from the Copernicus Climate Data Store (\url{{https://cds.climate.copernicus.eu/}}). ONI and related ENSO indices are available from NOAA climate-data portals. IDEAM station data are available through IDEAM and Colombia's open-data channels subject to provider terms and are not redistributed here. The analysis scripts, region definitions, selected derived regional datasets, final figures, main tables, and supplementary tables are included in the reproducibility package supplied with this submission and prepared for public release through the project GitHub repository. Large raw NetCDF files and restricted station products are excluded from redistribution.

\section*{{Acknowledgments}}

The authors thank IDEAM for maintaining national hydroclimatic observations, the Climate Hazards Center at the University of California, Santa Barbara, for CHIRPS, ECMWF/Copernicus for ERA5, and NOAA CPC for ENSO index products. The authors also acknowledge the Bureau of Meteorology of Australia for the MJO RMM data used in supplementary exploratory analyses.

\section*{{Conflicts of Interest}}

The authors declare no conflict of interest.

\section*{{Abbreviations}}

\noindent
\begin{{tabular}}{{@{{}}p{{0.25\textwidth}}p{{0.75\textwidth}}@{{}}}}
CHIRPS & Climate Hazards Group InfraRed Precipitation with Station data \\
CPC & Climate Prediction Center \\
DEM & Digital Elevation Model \\
DJF & December--February \\
ECMWF & European Centre for Medium-Range Weather Forecasts \\
ENSO & El Ni\~{{n}}o--Southern Oscillation \\
ERA5 & Fifth-generation ECMWF Reanalysis \\
FDR & False Discovery Rate \\
GPCC & Global Precipitation Climatology Centre \\
IDEAM & Instituto de Hidrolog\'{{i}}a, Meteorolog\'{{i}}a y Estudios Ambientales \\
JJA & June--August \\
MAE & Mean Absolute Error \\
MAM & March--May \\
MJO & Madden--Julian Oscillation \\
NOAA & National Oceanic and Atmospheric Administration \\
ONI & Oceanic Ni\~{{n}}o Index \\
RMM & Real-time Multivariate MJO index \\
RMSE & Root Mean Square Error \\
SHAP & SHapley Additive exPlanations \\
SON & September--November \\
SST & Sea Surface Temperature \\
\end{{tabular}}

\vspace{{12pt}}

\bibliography{{references}}

\end{{document}}
"""


def backup_existing() -> Path | None:
    if not TEX_PATH.exists():
        return None
    backup = MANUSCRIPT_DIR / "enso_colombia_paper_hidrologia_previous_before_reanalysis.tex"
    if not backup.exists():
        shutil.copy2(TEX_PATH, backup)
    return backup


def main() -> None:
    copy_main_figures()
    tables = build_tables()
    tex = build_tex(tables)
    backup = backup_existing()
    FINAL_MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_PATH.write_text(tex, encoding="utf-8")
    UPDATED_TEX_PATH.write_text(tex, encoding="utf-8")
    (FINAL_MANUSCRIPT_DIR / TEX_PATH.name).write_text(tex, encoding="utf-8")
    (FINAL_MANUSCRIPT_DIR / UPDATED_TEX_PATH.name).write_text(tex, encoding="utf-8")
    for name in ["references.bib", "compile_mdpi.bat"]:
        src = MANUSCRIPT_DIR / name
        if src.exists():
            shutil.copy2(src, FINAL_MANUSCRIPT_DIR / name)
    definitions_src = MANUSCRIPT_DIR / "Definitions"
    definitions_dst = FINAL_MANUSCRIPT_DIR / "Definitions"
    if definitions_src.exists() and not definitions_dst.exists():
        shutil.copytree(definitions_src, definitions_dst)

    notes = DOCS / "ARTICLE1_LATEX_MIGRATION_STATUS.md"
    notes.write_text(
        "\n".join(
            [
                "# Article 1 LaTeX Migration Status",
                "",
                f"Updated: {datetime.now().isoformat(timespec='seconds')}",
                "",
                f"Canonical MDPI file: `{TEX_PATH}`",
                f"Updated mirror: `{UPDATED_TEX_PATH}`",
                f"Backup of previous template: `{backup}`" if backup else "No previous template backup was needed.",
                "",
                "Main figures copied to `hidrologia_paper_v2/manuscript/figures/`.",
                "Main tables are embedded directly in the LaTeX file from `outputs/tables/paper_tables/`.",
                "The manuscript now uses the recalculated robust ONI lag and temporal validation metrics.",
                "CHIRPS-IDEAM is framed as comparison/evaluation, not strict independent validation.",
                "PDF compilation was not performed by this script; run `compile_mdpi.bat` or `pdflatex` locally after a LaTeX distribution is available.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("=" * 72)
    print("MDPI LATEX MANUSCRIPT BUILT")
    print("=" * 72)
    print(f"Canonical tex: {TEX_PATH}")
    print(f"Updated mirror: {UPDATED_TEX_PATH}")
    print(f"Backup: {backup}")
    print(f"Figures copied: {len(MAIN_FIGURES)}")
    print(f"Final manuscript mirror: {FINAL_MANUSCRIPT_DIR}")
    print(f"Status notes: {notes}")


if __name__ == "__main__":
    main()

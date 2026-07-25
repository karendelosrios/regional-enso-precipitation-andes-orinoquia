"""Build final Article 1 figure/table assets for manuscript assembly.

This script does not recalculate primary data products. It consolidates
reviewer-facing outputs from the robust lag inference, nested temporal
validation, CHIRPS-IDEAM comparison, and interpretability analyses into a
compact set of main-paper tables, figures, and captions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES_DIR, TABLES_DIR, BASE_DIR

ADV = TABLES_DIR / "advanced"
PAPER_TABLES = TABLES_DIR / "paper_tables"
PAPER_FIGURES = FIGURES_DIR / "paper"
DOCS = BASE_DIR / "docs"

REGION_ORDER = ["Andes", "Orinoquia"]
SEASON_ORDER = ["annual", "DJF", "MAM", "JJA", "SON"]
FEATURE_LABELS = {
    "oni_only": "ONI only",
    "oni_era5": "ONI + ERA5",
    "multi_index": "Climate indices + ERA5",
    "baseline": "Mean baseline",
}
INTERPRETABLE_MODELS = ["ZeroBaseline", "LinearRegression", "Ridge", "ElasticNet", "GAM"]


def ensure_dirs() -> None:
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return pd.read_csv(path)


def round_numeric(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=[np.number]).columns:
        out[col] = out[col].round(digits)
    return out


def build_robust_lag_table() -> pd.DataFrame:
    robust = read_csv(ADV / "robust_lag_correlations.csv")
    maxlag = read_csv(ADV / "max_lag_correlation_tests.csv")
    robust = robust[robust["index"] == "oni"].copy()
    maxlag = maxlag[maxlag["index"] == "oni"].copy()

    rows = []
    for _, row in maxlag.iterrows():
        region = row["region"]
        season = row["season"]
        best_lag = int(row["best_lag"])
        lag_col = row.get("best_lag_col", f"oni_lag_{best_lag}")
        match = robust[
            (robust["region"] == region)
            & (robust["season"] == season)
            & (robust["lag_col"] == lag_col)
        ]
        if match.empty:
            continue
        rrow = match.iloc[0]
        rows.append(
            {
                "region": region,
                "season": season,
                "best_lag_months": best_lag,
                "pearson_r": row["best_r"],
                "pearson_ci95_low": rrow.get("pearson_ci95_low", np.nan),
                "pearson_ci95_high": rrow.get("pearson_ci95_high", np.nan),
                "spearman_r": rrow.get("spearman_r", np.nan),
                "n_months": rrow.get("n", np.nan),
                "effective_n": rrow.get("n_eff", np.nan),
                "p_max_abs_lag": row.get("p_max_abs_lag", np.nan),
                "q_best_lag_fdr": rrow.get("pearson_q_fdr", np.nan),
            }
        )

    out = pd.DataFrame(rows)
    out["region"] = pd.Categorical(out["region"], REGION_ORDER, ordered=True)
    out["season"] = pd.Categorical(out["season"], SEASON_ORDER, ordered=True)
    out = out.sort_values(["region", "season"]).reset_index(drop=True)
    out = round_numeric(out, 3)
    out.to_csv(PAPER_TABLES / "table3_robust_oni_lag_sensitivity.csv", index=False)
    return out


def build_temporal_validation_table() -> pd.DataFrame:
    perf = read_csv(ADV / "nested_temporal_model_performance.csv")
    perf = perf[perf["validation"].astype(str).str.contains("fixed_1981_2010", na=False)].copy()
    perf = perf[perf["model"].isin(INTERPRETABLE_MODELS)].copy()

    rows = []
    for region in REGION_ORDER:
        region_df = perf[perf["region"] == region]
        baseline = region_df[region_df["model"] == "ZeroBaseline"]
        if not baseline.empty:
            brow = baseline.sort_values("RMSE").iloc[0]
            rows.append(
                {
                    "region": region,
                    "predictor_set": "baseline",
                    "selected_model": "ZeroBaseline",
                    "R2": brow["R2"],
                    "RMSE": brow["RMSE"],
                    "MAE": brow["MAE"],
                    "Pearson": brow.get("Pearson", brow.get("Pearson_obs_pred", np.nan)),
                    "Spearman": brow.get("Spearman", brow.get("Spearman_obs_pred", np.nan)),
                    "n_features": 0,
                    "n_train": brow["n_train"],
                    "n_test": brow["n_test"],
                }
            )
        for feature_set in ["oni_only", "oni_era5", "multi_index"]:
            subset = region_df[
                (region_df["feature_set"] == feature_set)
                & (region_df["model"] != "ZeroBaseline")
            ].copy()
            if subset.empty:
                continue
            best = subset.sort_values(["RMSE", "MAE"], ascending=True).iloc[0]
            rows.append(
                {
                    "region": region,
                    "predictor_set": feature_set,
                    "selected_model": best["model"],
                    "R2": best["R2"],
                    "RMSE": best["RMSE"],
                    "MAE": best["MAE"],
                    "Pearson": best.get("Pearson", best.get("Pearson_obs_pred", np.nan)),
                    "Spearman": best.get("Spearman", best.get("Spearman_obs_pred", np.nan)),
                    "n_features": best["n_features"],
                    "n_train": best["n_train"],
                    "n_test": best["n_test"],
                }
            )

    out = pd.DataFrame(rows)
    out["predictor_set_label"] = out["predictor_set"].map(FEATURE_LABELS)
    out = round_numeric(out, 3)
    out.to_csv(PAPER_TABLES / "table4_temporal_validation_summary.csv", index=False)
    return out


def build_interpretability_table() -> pd.DataFrame:
    interp_path = PAPER_TABLES / "table6_interpretability.csv"
    interp = read_csv(interp_path)
    rename_map = {
        "Familia": "Family",
        "Predictor": "Variable",
        "Coeficiente": "Coefficient",
    }
    interp = interp.rename(columns=rename_map)
    if "Abs_Coefficient" not in interp.columns and "Coefficient" in interp.columns:
        interp["Abs_Coefficient"] = interp["Coefficient"].abs()

    if {"Region", "Family", "Abs_Coefficient", "Variable", "Coefficient"}.issubset(interp.columns):
        group_rows = []
        for (region, family), group in interp.groupby(["Region", "Family"], dropna=False):
            top = group.sort_values("Abs_Coefficient", ascending=False).iloc[0]
            group_rows.append(
                {
                    "region": region,
                    "predictor_family": family,
                    "n_predictors": len(group),
                    "sum_abs_contribution": group["Abs_Coefficient"].sum(),
                    "strongest_predictor": top["Variable"],
                    "strongest_coefficient": top["Coefficient"],
                }
            )
        out = pd.DataFrame(group_rows)
    else:
        out = interp.copy()

    out = round_numeric(out, 3)
    out.to_csv(PAPER_TABLES / "table5_interpretability_summary.csv", index=False)
    return out


def plot_robust_lag_figure(table: pd.DataFrame) -> Path:
    robust = read_csv(ADV / "robust_lag_correlations.csv")
    annual = robust[
        (robust["season"] == "annual")
        & (robust["index"] == "oni")
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.15, 1.35]})

    heat = table.pivot(index="region", columns="season", values="pearson_r").reindex(
        index=REGION_ORDER, columns=SEASON_ORDER
    )
    im = axes[0].imshow(heat.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    axes[0].set_xticks(np.arange(len(SEASON_ORDER)), labels=SEASON_ORDER)
    axes[0].set_yticks(np.arange(len(REGION_ORDER)), labels=REGION_ORDER)
    axes[0].set_title("Best ONI lag by region and season", fontsize=11)
    for i, region in enumerate(REGION_ORDER):
        for j, season in enumerate(SEASON_ORDER):
            sub = table[(table["region"].astype(str) == region) & (table["season"].astype(str) == season)]
            if sub.empty:
                continue
            item = sub.iloc[0]
            p = item["p_max_abs_lag"]
            txt = f"r={item['pearson_r']:.2f}\nlag={int(item['best_lag_months'])}"
            if pd.notna(p):
                txt += f"\np={p:.3f}"
            color = "white" if abs(item["pearson_r"]) > 0.32 else "black"
            axes[0].text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Pearson r")

    colors = {"Andes": "#1f77b4", "Orinoquia": "#d95f02"}
    for region in REGION_ORDER:
        sub = annual[annual["region"] == region].sort_values("lag")
        if sub.empty:
            continue
        axes[1].plot(sub["lag"], sub["pearson_r"], marker="o", label=region, color=colors[region])
        if {"pearson_ci95_low", "pearson_ci95_high"}.issubset(sub.columns):
            axes[1].fill_between(
                sub["lag"],
                sub["pearson_ci95_low"],
                sub["pearson_ci95_high"],
                color=colors[region],
                alpha=0.18,
                linewidth=0,
            )
    axes[1].axhline(0, color="0.25", linewidth=0.8)
    axes[1].set_xticks(range(0, 7))
    axes[1].set_xlabel("ONI lag (months)")
    axes[1].set_ylabel("Annual Pearson r")
    axes[1].set_title("Annual lag-correlation with block-bootstrap CI", fontsize=11)
    axes[1].legend(frameon=False)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Robust ENSO-precipitation lag sensitivity", fontsize=13, y=1.03)
    fig.tight_layout()
    out = PAPER_FIGURES / "fig04_robust_oni_lag_sensitivity.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_temporal_validation_figure(table: pd.DataFrame) -> Path:
    plot_df = table[table["predictor_set"] != "baseline"].copy()
    feature_order = ["oni_only", "oni_era5", "multi_index"]
    x = np.arange(len(feature_order))
    width = 0.36
    colors = {"Andes": "#1f77b4", "Orinoquia": "#d95f02"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharex=True)
    for ax, metric, ylabel in [
        (axes[0], "R2", "Out-of-sample R2"),
        (axes[1], "RMSE", "RMSE of standardized anomaly"),
    ]:
        for offset, region in [(-width / 2, "Andes"), (width / 2, "Orinoquia")]:
            vals = []
            labels = []
            for fset in feature_order:
                sub = plot_df[(plot_df["region"] == region) & (plot_df["predictor_set"] == fset)]
                vals.append(float(sub[metric].iloc[0]) if not sub.empty else np.nan)
                labels.append(str(sub["selected_model"].iloc[0]) if not sub.empty else "")
            ax.bar(x + offset, vals, width, label=region, color=colors[region], alpha=0.88)
        ax.axhline(0, color="0.25", linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [FEATURE_LABELS[k] for k in feature_order], rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False)

    axes[0].set_title("Predictive skill")
    axes[1].set_title("Prediction error")
    fig.suptitle("Temporal validation of interpretable regional models", fontsize=13, y=1.03)
    fig.tight_layout()
    out = PAPER_FIGURES / "fig08_temporal_validation_summary.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def write_caption_plan() -> Path:
    path = DOCS / "ARTICLE1_FINAL_FIGURES_TABLES_CAPTIONS.md"
    path.write_text(
        """# Article 1 Final Figures, Tables, and Captions

## Main-Figure Set

**Figure 1. Study area and regional domains.** Colombia study area showing the Andes and Orinoquia analysis polygons, departmental boundaries, and spatial context for the regional comparison.

**Figure 2. CHIRPS-IDEAM comparison.** Compact regional and station-level comparison between CHIRPS and IDEAM precipitation records. This figure should be described as a comparison/evaluation against IDEAM stations, not as a strictly independent validation unless independence can be documented.

**Figure 3. Seasonal climatology and ENSO composite anomalies.** Spatial context for mean seasonal precipitation and standardized anomaly differences between El Nino and La Nina conditions, masked to Colombia and overlaid with the Andes and Orinoquia polygons.

**Figure 4. Robust ONI lag sensitivity.** Best ONI lag correlations by region and season, using maximum absolute lag testing to account for lag selection, together with annual lag-correlation curves and block-bootstrap confidence intervals.

**Figure 5. Temporal validation of interpretable regional models.** Fixed temporal split performance for baseline, ONI-only, ONI+ERA5, and multi-index predictor sets. The main text should emphasize interpretable predictive modeling rather than operational forecasting.

**Figure 6. Predictive skill and interpretability summary.** Regional comparison of model skill and predictor contributions, with RF/XGBoost retained as comparison models and Ridge/ElasticNet/GAM framed as interpretable references.

**Figure 7. Modeling and physical interpretation framework.** Workflow diagram connecting raw hydroclimatic data, derived anomalies and predictors, robust inference, temporal validation, and physically cautious interpretation.

## Main Tables

**Table 1. Data sources.** Raw and derived datasets used for Article 1.

**Table 2. Regional characteristics.** Andes and Orinoquia domain summaries, including CHIRPS pixels, precipitation climatology, topographic context, seasonal range, and anomaly variability.

**Table 3. Robust ONI lag sensitivity.** Best lag, Pearson/Spearman association, block-bootstrap uncertainty, effective sample size, and max-lag p/q values by region and season.

**Table 4. Temporal validation summary.** Selected interpretable model per region and predictor set under the fixed 1981-2010 training and 2011-2026 testing split.

**Table 5. Interpretability summary.** Predictor-family contributions and strongest predictors from the main interpretable modeling outputs.

## Supplementary Placement

Classification, extremes, detailed topographic spatial modeling, MJO, causality diagnostics, changepoints, full station-by-station tables, and expanded model grids should remain in the supplement.
""",
        encoding="utf-8",
    )
    return path


def main() -> None:
    ensure_dirs()
    lag_table = build_robust_lag_table()
    val_table = build_temporal_validation_table()
    interp_table = build_interpretability_table()
    lag_fig = plot_robust_lag_figure(lag_table)
    val_fig = plot_temporal_validation_figure(val_table)
    caption_doc = write_caption_plan()

    print("=" * 72)
    print("FINAL ARTICLE 1 ASSETS BUILT")
    print("=" * 72)
    print(f"Table 3 rows: {len(lag_table)}")
    print(f"Table 4 rows: {len(val_table)}")
    print(f"Table 5 rows: {len(interp_table)}")
    print(f"Lag figure: {lag_fig}")
    print(f"Validation figure: {val_fig}")
    print(f"Caption plan: {caption_doc}")


if __name__ == "__main__":
    main()

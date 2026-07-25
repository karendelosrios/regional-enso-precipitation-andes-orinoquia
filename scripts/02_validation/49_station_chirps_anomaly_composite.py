"""
49_station_chirps_anomaly_composite.py

Build a supplementary/main-candidate composite comparing monthly standardized
precipitation anomalies from IDEAM stations and collocated CHIRPS pixels.

This script does not modify dataset_monthly_integrated.csv. It uses the paired
station-pixel table from script 46 and computes station-specific calendar-month
standardized anomalies using the 1981-2010 baseline.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR


BASELINE_START = "1981-01-01"
BASELINE_END = "2010-12-31"
MIN_BASELINE_MONTHS_PER_CALENDAR_MONTH = 10

PAIRS_IN = DATA_PROCESSED / "chirps_ideam_station_pairs_monthly.csv"
ANOM_PAIRS_OUT = DATA_PROCESSED / "chirps_ideam_station_anomaly_pairs_monthly.csv"
SUMMARY_OUT = TABLES_DIR / "advanced" / "chirps_ideam_station_anomaly_monthly_summary.csv"
METRICS_OUT = TABLES_DIR / "advanced" / "chirps_ideam_station_anomaly_validation_by_region.csv"
FIG_OUT = FIGURES_DIR / "advanced" / "fig49_chirps_ideam_station_anomaly_composite.png"


def corr(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 12:
        return np.nan, np.nan
    r, p = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
    return float(r), float(p)


def compute_anomalies(pairs: pd.DataFrame) -> pd.DataFrame:
    pairs = pairs.copy()
    pairs["date"] = pd.to_datetime(pairs["date"])
    pairs = pairs[
        pairs["project_region"].isin(["Andes", "Orinoquia"])
        & (pairs["quality_flag"] == "valid")
        & pairs["ideam_precip_mm"].notna()
        & pairs["chirps_precip_mm"].notna()
        & (pairs["ideam_precip_mm"] >= 0)
        & (pairs["chirps_precip_mm"] >= 0)
    ].copy()

    baseline = pairs[(pairs["date"] >= BASELINE_START) & (pairs["date"] <= BASELINE_END)].copy()
    clim = (
        baseline.groupby(["station_id", "month"])
        .agg(
            ideam_mean=("ideam_precip_mm", "mean"),
            ideam_std=("ideam_precip_mm", "std"),
            chirps_mean=("chirps_precip_mm", "mean"),
            chirps_std=("chirps_precip_mm", "std"),
            n_baseline=("date", "count"),
        )
        .reset_index()
    )
    clim = clim[
        (clim["n_baseline"] >= MIN_BASELINE_MONTHS_PER_CALENDAR_MONTH)
        & (clim["ideam_std"] > 0)
        & (clim["chirps_std"] > 0)
    ].copy()

    out = pairs.merge(clim, on=["station_id", "month"], how="inner")
    out["ideam_anomaly_z"] = (out["ideam_precip_mm"] - out["ideam_mean"]) / out["ideam_std"]
    out["chirps_anomaly_z"] = (out["chirps_precip_mm"] - out["chirps_mean"]) / out["chirps_std"]
    out["anomaly_residual_z"] = out["chirps_anomaly_z"] - out["ideam_anomaly_z"]
    keep = [
        "station_id",
        "station_name",
        "latitude",
        "longitude",
        "elevation_m",
        "project_region",
        "date",
        "year",
        "month",
        "regional_season",
        "ideam_precip_mm",
        "chirps_precip_mm",
        "ideam_anomaly_z",
        "chirps_anomaly_z",
        "anomaly_residual_z",
        "station_pixel_distance_km",
        "n_baseline",
    ]
    return out[keep].replace([np.inf, -np.inf], np.nan).dropna(subset=["ideam_anomaly_z", "chirps_anomaly_z"])


def summarize(anom: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        anom.groupby(["project_region", "date", "year", "month", "regional_season"])
        .agg(
            ideam_anomaly_z=("ideam_anomaly_z", "mean"),
            chirps_anomaly_z=("chirps_anomaly_z", "mean"),
            anomaly_residual_z=("anomaly_residual_z", "mean"),
            n_stations=("station_id", "nunique"),
        )
        .reset_index()
    )

    rows = []
    for region, sub in summary.groupby("project_region"):
        r, p = corr(sub["ideam_anomaly_z"], sub["chirps_anomaly_z"])
        diff = sub["chirps_anomaly_z"] - sub["ideam_anomaly_z"]
        rows.append(
            {
                "project_region": region,
                "period_start": sub["date"].min().date(),
                "period_end": sub["date"].max().date(),
                "n_months": int(len(sub)),
                "mean_n_stations": float(sub["n_stations"].mean()),
                "median_n_stations": float(sub["n_stations"].median()),
                "r_monthly_anomaly": r,
                "p_monthly_anomaly": p,
                "rmse_z": float(np.sqrt(np.nanmean(diff**2))),
                "mae_z": float(np.nanmean(np.abs(diff))),
                "bias_z": float(np.nanmean(diff)),
                "std_residual_z": float(np.nanstd(diff, ddof=1)),
            }
        )
    return summary, pd.DataFrame(rows)


def make_figure(summary: pd.DataFrame, metrics: pd.DataFrame) -> None:
    colors = {"Andes": "#2F7E6D", "Orinoquia": "#B76E2B"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), gridspec_kw={"height_ratios": [1.1, 0.9]})

    for ax, region in zip(axes[0], ["Andes", "Orinoquia"]):
        sub = summary[summary["project_region"] == region].sort_values("date")
        ax.axhline(0, color="0.25", lw=0.8)
        ax.plot(sub["date"], sub["ideam_anomaly_z"], color="0.25", alpha=0.22, lw=0.5)
        ax.plot(sub["date"], sub["chirps_anomaly_z"], color=colors[region], alpha=0.18, lw=0.5)
        ax.plot(sub["date"], sub["ideam_anomaly_z"].rolling(12, min_periods=6).mean(), color="black", lw=1.8, label="IDEAM stations, 12-mo mean")
        ax.plot(sub["date"], sub["chirps_anomaly_z"].rolling(12, min_periods=6).mean(), color=colors[region], lw=1.8, label="CHIRPS nearest pixels, 12-mo mean")
        m = metrics[metrics["project_region"] == region].iloc[0]
        ax.set_title(f"{region}: monthly standardized anomalies (r={m['r_monthly_anomaly']:.2f}, RMSE={m['rmse_z']:.2f} z)")
        ax.set_ylabel("Anomaly (z)")
        ax.grid(True, axis="y", color="0.9")
        ax.set_ylim(-2.6, 2.6)
        ax.xaxis.set_major_locator(mdates.YearLocator(base=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0, 0].legend(frameon=False, loc="upper right")

    ax = axes[1, 0]
    for region in ["Andes", "Orinoquia"]:
        sub = summary[summary["project_region"] == region]
        ax.scatter(sub["ideam_anomaly_z"], sub["chirps_anomaly_z"], s=12, alpha=0.35, color=colors[region], label=region)
    lim = 2.6
    ax.plot([-lim, lim], [-lim, lim], color="0.2", lw=1, ls="--")
    ax.axhline(0, color="0.8", lw=0.7)
    ax.axvline(0, color="0.8", lw=0.7)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("IDEAM station anomaly (z)")
    ax.set_ylabel("CHIRPS pixel anomaly (z)")
    ax.set_title("Regional monthly anomaly agreement")
    ax.legend(frameon=False)
    ax.grid(True, color="0.92")

    ax = axes[1, 1]
    month_summary = (
        summary.groupby(["project_region", "month"])["anomaly_residual_z"]
        .mean()
        .reset_index()
    )
    width = 0.36
    months = np.arange(1, 13)
    for offset, region in [(-width / 2, "Andes"), (width / 2, "Orinoquia")]:
        sub = month_summary[month_summary["project_region"] == region].set_index("month").reindex(months)
        ax.bar(months + offset, sub["anomaly_residual_z"], width=width, color=colors[region], alpha=0.75, label=region)
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_xticks(months)
    ax.set_xlabel("Calendar month")
    ax.set_ylabel("CHIRPS - IDEAM anomaly (z)")
    ax.set_title("Mean seasonal anomaly residual")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", color="0.92")

    fig.suptitle("IDEAM Station and CHIRPS Monthly Precipitation Anomaly Composite", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("49: IDEAM station vs CHIRPS anomaly composite")
    pairs = pd.read_csv(PAIRS_IN)
    anom = compute_anomalies(pairs)
    anom.to_csv(ANOM_PAIRS_OUT, index=False)
    summary, metrics = summarize(anom)
    summary.to_csv(SUMMARY_OUT, index=False)
    metrics.to_csv(METRICS_OUT, index=False)
    make_figure(summary, metrics)
    print(f"Anomaly pairs: {len(anom):,}")
    print(metrics.to_string(index=False))
    print(f"Wrote {ANOM_PAIRS_OUT}")
    print(f"Wrote {SUMMARY_OUT}")
    print(f"Wrote {METRICS_OUT}")
    print(f"Wrote {FIG_OUT}")


if __name__ == "__main__":
    main()

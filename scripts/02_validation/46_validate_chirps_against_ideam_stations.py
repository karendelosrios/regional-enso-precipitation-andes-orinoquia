"""
Script 46: Station-pixel comparison of CHIRPS against IDEAM gauges.

This script compares monthly CHIRPS precipitation with cleaned IDEAM station
monthly totals produced by script 47. It does not modify the main integrated
dataset and does not interpolate station observations. The comparison is
treated as a station-based evaluation, not as strict independent validation,
unless CHIRPS calibration-source independence is documented externally.

Outputs
-------
data/processed/chirps_ideam_station_pairs_monthly.csv
outputs/tables/advanced/chirps_ideam_station_validation_by_station.csv
outputs/tables/advanced/chirps_ideam_station_validation_by_region.csv
outputs/tables/advanced/chirps_ideam_station_validation_by_region_season.csv
outputs/tables/advanced/chirps_ideam_station_validation_sensitivity.csv
outputs/tables/advanced/chirps_ideam_validation_station_vs_gridded_summary.csv
outputs/figures/advanced/fig46_chirps_ideam_station_scatter.png
outputs/figures/advanced/fig46_chirps_ideam_station_metrics_map.png
outputs/figures/advanced/fig46_chirps_ideam_station_bias_by_month.png
outputs/figures/advanced/fig46_chirps_ideam_station_validation_summary.png
"""

from __future__ import annotations

import math
import re
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import CHIRPS_DIR, DATA_PROCESSED, FIGURES_DIR, REGIONS_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

STATION_FILE = DATA_PROCESSED / "ideam_station_monthly_precip.csv"
REGIONS_FILE = REGIONS_DIR / "regions_andes_orinoquia.geojson"

PAIRS_FILE = DATA_PROCESSED / "chirps_ideam_station_pairs_monthly.csv"
STATION_METRICS_FILE = TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_station.csv"
REGION_METRICS_FILE = TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region.csv"
SEASON_METRICS_FILE = TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region_season.csv"
SENSITIVITY_FILE = TABLES_DIR / "advanced" / "chirps_ideam_station_validation_sensitivity.csv"
COMPARISON_FILE = TABLES_DIR / "advanced" / "chirps_ideam_validation_station_vs_gridded_summary.csv"

GRIDDED_VALIDATION_FILE = TABLES_DIR / "advanced" / "chirps_ideam_validation_metrics_by_region_season.csv"

FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV.mkdir(parents=True, exist_ok=True)
TAB_ADV.mkdir(parents=True, exist_ok=True)

MIN_MONTHS_DEFAULT = 36
MIN_MONTHS_SENSITIVITY = [36, 120, 240]
REGIONS = ["Andes", "Orinoquia"]


def parse_year(path: Path) -> int | None:
    match = re.search(r"chirps-v2\.0\.(\d{4})\.monthly\.nc", path.name)
    return int(match.group(1)) if match else None


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km for scalar or array inputs."""
    radius = 6371.0
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return radius * 2 * np.arcsin(np.sqrt(a))


def regional_season(region: str, month: int) -> str:
    if region == "Andes":
        if month in (12, 1, 2):
            return "dry_DJF"
        if month in (3, 4, 5):
            return "wet1_MAM"
        if month in (6, 7, 8):
            return "midyear_dry_JJA"
        return "wet2_SON"
    if region == "Orinoquia":
        if month in (12, 1, 2, 3):
            return "dry_DJFM"
        if month in (4, 5):
            return "onset_AM"
        if month in (6, 7, 8):
            return "wet_JJA"
        return "late_wet_SON"
    return "Outside"


def season_months(label: str) -> str:
    lookup = {
        "dry_DJF": "12,1,2",
        "wet1_MAM": "3,4,5",
        "midyear_dry_JJA": "6,7,8",
        "wet2_SON": "9,10,11",
        "dry_DJFM": "12,1,2,3",
        "onset_AM": "4,5",
        "wet_JJA": "6,7,8",
        "late_wet_SON": "9,10,11",
    }
    return lookup.get(label, "")


def calc_metrics(obs, sim, min_n: int = MIN_MONTHS_DEFAULT) -> dict[str, float] | None:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0) & (sim >= 0)
    obs = obs[valid]
    sim = sim[valid]
    n = len(obs)
    if n < min_n:
        return None

    err = sim - obs
    obs_mean = float(np.mean(obs))
    sim_mean = float(np.mean(sim))
    obs_std = float(np.std(obs, ddof=1)) if n > 1 else np.nan
    sim_std = float(np.std(sim, ddof=1)) if n > 1 else np.nan

    pearson = np.nan
    if obs_std > 0 and sim_std > 0:
        pearson = float(np.corrcoef(obs, sim)[0, 1])
    spearman = pd.Series(obs).corr(pd.Series(sim), method="spearman")

    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    pbias = float(100 * np.sum(err) / np.sum(obs)) if np.sum(obs) != 0 else np.nan

    denom = float(np.sum((obs - obs_mean) ** 2))
    nse = float(1 - np.sum((sim - obs) ** 2) / denom) if denom > 0 else np.nan

    if np.isfinite(pearson) and obs_std > 0 and obs_mean != 0:
        alpha = sim_std / obs_std
        beta = sim_mean / obs_mean
        kge = float(1 - math.sqrt((pearson - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
    else:
        kge = np.nan

    return {
        "n_months": int(n),
        "r": pearson,
        "spearman_r": float(spearman) if pd.notna(spearman) else np.nan,
        "rmse_mm": rmse,
        "mae_mm": mae,
        "bias_mm": bias,
        "pbias_percent": pbias,
        "nse": nse,
        "kge": kge,
        "mean_ideam_mm": obs_mean,
        "mean_chirps_mm": sim_mean,
        "max_ideam_mm": float(np.max(obs)),
        "max_chirps_mm": float(np.max(sim)),
    }


def load_station_data() -> pd.DataFrame:
    cols = [
        "station_id", "station_name", "latitude", "longitude", "elevation_m",
        "project_region", "date", "year", "month", "precip_mm", "quality_flag",
    ]
    stations = pd.read_csv(STATION_FILE, usecols=cols, dtype={"station_id": str})
    stations["date"] = pd.to_datetime(stations["date"]).dt.to_period("M").dt.to_timestamp()
    stations["precip_mm"] = pd.to_numeric(stations["precip_mm"], errors="coerce")
    stations = stations[
        stations["project_region"].isin(REGIONS)
        & stations["precip_mm"].notna()
        & (stations["precip_mm"] >= 0)
        & (stations["quality_flag"] == "valid")
        & stations["latitude"].between(-5.5, 16.5)
        & stations["longitude"].between(-82.5, -65.5)
    ].copy()
    stations["station_id"] = stations["station_id"].astype(str)
    return stations


def station_metadata(stations: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [
        "station_id", "station_name", "latitude", "longitude", "elevation_m", "project_region",
    ]
    meta = (
        stations[meta_cols]
        .drop_duplicates("station_id")
        .sort_values(["project_region", "station_id"])
        .reset_index(drop=True)
    )
    return meta


def extract_chirps_for_stations(meta: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    chirps_files = {parse_year(p): p for p in sorted(CHIRPS_DIR.glob("chirps-v2.0.*.monthly.nc"))}
    chirps_files = {year: path for year, path in chirps_files.items() if year is not None}
    missing = [year for year in years if year not in chirps_files]
    if missing:
        print(f"  Warning: missing CHIRPS yearly files for {missing[:5]}{'...' if len(missing) > 5 else ''}")

    lat_points = xr.DataArray(meta["latitude"].to_numpy(float), dims="station")
    lon_points = xr.DataArray(meta["longitude"].to_numpy(float), dims="station")
    station_ids = meta["station_id"].to_numpy(str)
    chunks = []

    lat_min, lat_max = meta["latitude"].min() - 0.2, meta["latitude"].max() + 0.2
    lon_min, lon_max = meta["longitude"].min() - 0.2, meta["longitude"].max() + 0.2

    for year in years:
        path = chirps_files.get(year)
        if path is None:
            continue
        with xr.open_dataset(path) as ds:
            ds = ds.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))
            if "precip" not in ds:
                raise KeyError(f"CHIRPS variable 'precip' not found in {path}")
            selected = ds["precip"].sel(latitude=lat_points, longitude=lon_points, method="nearest")
            selected = selected.assign_coords(station=("station", station_ids)).load()
            chunk = selected.to_dataframe(name="chirps_precip_mm").reset_index()
            chunk = chunk.rename(
                columns={
                    "station": "station_id",
                    "time": "date",
                    "latitude": "chirps_pixel_lat",
                    "longitude": "chirps_pixel_lon",
                }
            )
            chunk["date"] = pd.to_datetime(chunk["date"]).dt.to_period("M").dt.to_timestamp()
            chunks.append(
                chunk[["station_id", "date", "chirps_precip_mm", "chirps_pixel_lat", "chirps_pixel_lon"]]
            )
        print(f"  Extracted CHIRPS nearest pixels for {year}")

    if not chunks:
        raise RuntimeError("No CHIRPS station extractions were produced.")
    chirps = pd.concat(chunks, ignore_index=True)
    chirps["station_id"] = chirps["station_id"].astype(str)
    return chirps


def build_pairs(stations: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    years = sorted(stations["year"].unique().astype(int).tolist())
    chirps = extract_chirps_for_stations(meta, years)
    common_start = max(stations["date"].min(), chirps["date"].min())
    common_end = min(stations["date"].max(), chirps["date"].max())

    stations = stations[(stations["date"] >= common_start) & (stations["date"] <= common_end)].copy()
    chirps = chirps[(chirps["date"] >= common_start) & (chirps["date"] <= common_end)].copy()

    pairs = stations.merge(chirps, on=["station_id", "date"], how="inner")
    pairs = pairs.rename(columns={"precip_mm": "ideam_precip_mm"})
    pairs["chirps_precip_mm"] = pd.to_numeric(pairs["chirps_precip_mm"], errors="coerce")
    pairs = pairs[pairs["chirps_precip_mm"].notna() & (pairs["chirps_precip_mm"] >= 0)].copy()

    pairs["residual_mm"] = pairs["chirps_precip_mm"] - pairs["ideam_precip_mm"]
    pairs["abs_error_mm"] = pairs["residual_mm"].abs()
    pairs["relative_bias_percent"] = np.where(
        pairs["ideam_precip_mm"] > 0,
        100 * pairs["residual_mm"] / pairs["ideam_precip_mm"],
        np.nan,
    )
    pairs["station_pixel_distance_km"] = haversine_km(
        pairs["latitude"],
        pairs["longitude"],
        pairs["chirps_pixel_lat"],
        pairs["chirps_pixel_lon"],
    )
    pairs["regional_season"] = [
        regional_season(region, month)
        for region, month in zip(pairs["project_region"], pairs["month"])
    ]

    keep_cols = [
        "station_id", "station_name", "latitude", "longitude", "elevation_m",
        "project_region", "date", "year", "month", "ideam_precip_mm",
        "chirps_precip_mm", "residual_mm", "abs_error_mm", "relative_bias_percent",
        "station_pixel_distance_km", "quality_flag", "regional_season",
        "chirps_pixel_lat", "chirps_pixel_lon",
    ]
    pairs = pairs[keep_cols].sort_values(["project_region", "station_id", "date"])
    return pairs, str(common_start.date()), str(common_end.date())


def compute_station_metrics(pairs: pd.DataFrame, min_months: int = MIN_MONTHS_DEFAULT) -> pd.DataFrame:
    rows = []
    group_cols = ["station_id", "station_name", "project_region", "latitude", "longitude", "elevation_m"]
    for keys, group in pairs.groupby(group_cols, sort=False):
        metrics = calc_metrics(group["ideam_precip_mm"], group["chirps_precip_mm"], min_n=min_months)
        if metrics is None:
            continue
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "first_date": group["date"].min().date(),
                "last_date": group["date"].max().date(),
            }
        )
        row.update(metrics)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["project_region", "station_id"]).reset_index(drop=True)


def compute_region_metrics(station_metrics: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, sm in station_metrics.groupby("project_region"):
        region_pairs = pairs[pairs["project_region"] == region]
        rows.append(
            {
                "project_region": region,
                "n_stations": int(len(sm)),
                "n_pairs": int(len(region_pairs)),
                "period_start": region_pairs["date"].min().date(),
                "period_end": region_pairs["date"].max().date(),
                "median_r": sm["r"].median(),
                "mean_r": sm["r"].mean(),
                "median_rmse_mm": sm["rmse_mm"].median(),
                "mean_rmse_mm": sm["rmse_mm"].mean(),
                "median_mae_mm": sm["mae_mm"].median(),
                "mean_mae_mm": sm["mae_mm"].mean(),
                "median_bias_mm": sm["bias_mm"].median(),
                "mean_bias_mm": sm["bias_mm"].mean(),
                "median_pbias_percent": sm["pbias_percent"].median(),
                "mean_pbias_percent": sm["pbias_percent"].mean(),
                "median_nse": sm["nse"].median(),
                "median_kge": sm["kge"].median(),
            }
        )
    return pd.DataFrame(rows)


def compute_region_season_metrics(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (region, season), group in pairs.groupby(["project_region", "regional_season"]):
        metrics = calc_metrics(group["ideam_precip_mm"], group["chirps_precip_mm"], min_n=MIN_MONTHS_DEFAULT)
        if metrics is None:
            continue
        rows.append(
            {
                "project_region": region,
                "season_system": "regional_hydroclimate",
                "season_label": season,
                "months": season_months(season),
                "n_stations": int(group["station_id"].nunique()),
                "n_pairs": int(len(group)),
                "period_start": group["date"].min().date(),
                "period_end": group["date"].max().date(),
                **metrics,
            }
        )
    out = pd.DataFrame(rows)
    order = [
        "project_region", "season_system", "season_label", "months",
        "n_stations", "n_pairs", "period_start", "period_end",
        "r", "spearman_r", "rmse_mm", "mae_mm", "bias_mm", "pbias_percent",
        "nse", "kge", "mean_ideam_mm", "mean_chirps_mm",
    ]
    return out[[c for c in order if c in out.columns]]


def compute_sensitivity(station_metrics: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in MIN_MONTHS_SENSITIVITY:
        valid_station_ids = station_metrics.loc[station_metrics["n_months"] >= threshold, "station_id"]
        subset_pairs = pairs[pairs["station_id"].isin(valid_station_ids)]
        subset_metrics = station_metrics[station_metrics["station_id"].isin(valid_station_ids)]
        for region in REGIONS:
            sm = subset_metrics[subset_metrics["project_region"] == region]
            rp = subset_pairs[subset_pairs["project_region"] == region]
            if sm.empty:
                continue
            rows.append(
                {
                    "min_months_threshold": threshold,
                    "project_region": region,
                    "n_stations": int(len(sm)),
                    "n_pairs": int(len(rp)),
                    "median_r": sm["r"].median(),
                    "median_rmse_mm": sm["rmse_mm"].median(),
                    "median_mae_mm": sm["mae_mm"].median(),
                    "median_bias_mm": sm["bias_mm"].median(),
                    "median_pbias_percent": sm["pbias_percent"].median(),
                    "median_nse": sm["nse"].median(),
                    "median_kge": sm["kge"].median(),
                }
            )
    return pd.DataFrame(rows)


def create_gridded_comparison(region_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in region_metrics.iterrows():
        rows.append(
            {
                "validation_type": "IDEAM station point comparison",
                "project_region": row["project_region"],
                "n_units": int(row["n_stations"]),
                "r_or_median_r": row["median_r"],
                "rmse_or_median_rmse": row["median_rmse_mm"],
                "bias_or_median_bias": row["median_bias_mm"],
                "interpretation": "Gauge point-to-CHIRPS pixel comparison; strict independence from CHIRPS calibration sources is not assumed.",
            }
        )

    if GRIDDED_VALIDATION_FILE.exists():
        gridded = pd.read_csv(GRIDDED_VALIDATION_FILE)
        annual = gridded[(gridded["season"] == "Annual") & gridded["region"].isin(REGIONS)]
        for _, row in annual.iterrows():
            rows.append(
                {
                    "validation_type": "IDEAM gridded reference comparison",
                    "project_region": row["region"],
                    "n_units": int(row.get("n_grid_cells", np.nan)),
                    "r_or_median_r": row.get("r", np.nan),
                    "rmse_or_median_rmse": row.get("rmse_mm_month", np.nan),
                    "bias_or_median_bias": row.get("bias_chirps_minus_ideam_mm_month", np.nan),
                    "interpretation": "Station-informed gridded reference; less scale mismatch but not gauge-only independent.",
                }
            )
    return pd.DataFrame(rows)


def save_tables(pairs: pd.DataFrame, station_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pairs.to_csv(PAIRS_FILE, index=False)
    station_metrics.to_csv(STATION_METRICS_FILE, index=False)
    region_metrics = compute_region_metrics(station_metrics, pairs)
    season_metrics = compute_region_season_metrics(pairs)
    sensitivity = compute_sensitivity(station_metrics, pairs)
    comparison = create_gridded_comparison(region_metrics)
    region_metrics.to_csv(REGION_METRICS_FILE, index=False)
    season_metrics.to_csv(SEASON_METRICS_FILE, index=False)
    sensitivity.to_csv(SENSITIVITY_FILE, index=False)
    comparison.to_csv(COMPARISON_FILE, index=False)
    return region_metrics, season_metrics, sensitivity


def plot_scatter(pairs: pd.DataFrame, region_metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    colors = {"Andes": "#2f6f8f", "Orinoquia": "#8a9a36"}
    max_val = float(np.nanpercentile(pairs[["ideam_precip_mm", "chirps_precip_mm"]].to_numpy(), 99.5))
    max_val = max(100, min(max_val, 1500))

    for ax, region in zip(axes, REGIONS):
        data = pairs[pairs["project_region"] == region]
        if len(data) > 60000:
            data = data.sample(60000, random_state=46)
        ax.scatter(
            data["ideam_precip_mm"],
            data["chirps_precip_mm"],
            s=4,
            alpha=0.12,
            color=colors[region],
            edgecolor="none",
        )
        ax.plot([0, max_val], [0, max_val], color="0.2", linewidth=1.2)
        metrics = region_metrics.set_index("project_region").loc[region]
        ax.text(
            0.04,
            0.96,
            f"median r = {metrics['median_r']:.2f}\nmedian RMSE = {metrics['median_rmse_mm']:.1f} mm\nmedian bias = {metrics['median_bias_mm']:.1f} mm",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.9),
        )
        ax.set_title(region)
        ax.set_xlabel("IDEAM station precipitation (mm/month)")
        ax.grid(alpha=0.25)
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
    axes[0].set_ylabel("CHIRPS nearest pixel precipitation (mm/month)")
    fig.suptitle("CHIRPS vs IDEAM station monthly precipitation", fontweight="bold")
    fig.tight_layout()
    out = FIG_ADV / "fig46_chirps_ideam_station_scatter.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_map(station_metrics: pd.DataFrame) -> None:
    regions = gpd.read_file(REGIONS_FILE).to_crs("EPSG:4326")
    gdf = gpd.GeoDataFrame(
        station_metrics.copy(),
        geometry=gpd.points_from_xy(station_metrics["longitude"], station_metrics["latitude"]),
        crs="EPSG:4326",
    )
    fig, ax = plt.subplots(figsize=(8, 9))
    regions.boundary.plot(ax=ax, color="0.25", linewidth=1.0)
    gdf.plot(
        ax=ax,
        column="r",
        cmap="viridis",
        markersize=np.clip(18 + gdf["n_months"] / 20, 18, 48),
        legend=True,
        legend_kwds={"label": "Pearson r"},
        alpha=0.85,
        edgecolor="white",
        linewidth=0.15,
    )
    ax.set_title("Station-level CHIRPS comparison skill", fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(-82, -66)
    ax.set_ylim(-5, 13.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = FIG_ADV / "fig46_chirps_ideam_station_metrics_map.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bias_by_month(pairs: pd.DataFrame) -> None:
    monthly = (
        pairs.groupby(["project_region", "month"])["residual_mm"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {"Andes": "#2f6f8f", "Orinoquia": "#8a9a36"}
    for region in REGIONS:
        sub = monthly[monthly["project_region"] == region]
        ax.plot(sub["month"], sub["mean"], marker="o", linewidth=2, color=colors[region], label=f"{region} mean")
        ax.plot(sub["month"], sub["median"], linestyle="--", linewidth=1.5, color=colors[region], alpha=0.8, label=f"{region} median")
    ax.axhline(0, color="0.2", linewidth=1)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel("CHIRPS minus IDEAM (mm/month)")
    ax.set_title("Monthly bias from IDEAM station comparison", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    out = FIG_ADV / "fig46_chirps_ideam_station_bias_by_month.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_summary(station_metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = {"Andes": "#2f6f8f", "Orinoquia": "#8a9a36"}

    metrics = [
        ("r", "Pearson r"),
        ("rmse_mm", "RMSE (mm/month)"),
        ("bias_mm", "Bias (mm/month)"),
    ]
    for ax, (col, label) in zip(axes.ravel()[:3], metrics):
        data = [station_metrics.loc[station_metrics["project_region"] == region, col].dropna() for region in REGIONS]
        bp = ax.boxplot(data, labels=REGIONS, patch_artist=True, showfliers=False)
        for patch, region in zip(bp["boxes"], REGIONS):
            patch.set_facecolor(colors[region])
            patch.set_alpha(0.65)
        if col == "bias_mm":
            ax.axhline(0, color="0.2", linewidth=1)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)

    ax = axes.ravel()[3]
    counts = station_metrics.groupby("project_region")["station_id"].nunique().reindex(REGIONS)
    ax.bar(counts.index, counts.values, color=[colors[r] for r in counts.index])
    ax.set_ylabel("Valid stations")
    ax.set_title("Stations with >= 36 paired months")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("IDEAM station-pixel CHIRPS comparison summary", fontweight="bold")
    fig.tight_layout()
    out = FIG_ADV / "fig46_chirps_ideam_station_validation_summary.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_figures(pairs: pd.DataFrame, station_metrics: pd.DataFrame, region_metrics: pd.DataFrame) -> None:
    plot_scatter(pairs, region_metrics)
    plot_metrics_map(station_metrics)
    plot_bias_by_month(pairs)
    plot_summary(station_metrics)


def main() -> None:
    print("=" * 70)
    print("SCRIPT 46: CHIRPS VS IDEAM STATION-PIXEL COMPARISON")
    print("=" * 70)
    print("\n1. Loading cleaned IDEAM monthly station data")
    stations = load_station_data()
    meta = station_metadata(stations)
    print(f"  Valid station-month rows: {len(stations):,}")
    print(f"  Stations in comparison domain: {len(meta):,}")
    print(meta["project_region"].value_counts().to_string())

    print("\n2. Extracting nearest CHIRPS monthly pixel for each station")
    pairs, common_start, common_end = build_pairs(stations, meta)
    print(f"  Common period: {common_start} to {common_end}")
    print(f"  Paired station-months: {len(pairs):,}")

    print("\n3. Computing station, regional, seasonal, and sensitivity metrics")
    station_metrics = compute_station_metrics(pairs)
    region_metrics, season_metrics, sensitivity = save_tables(pairs, station_metrics)
    print(f"  Station metrics: {len(station_metrics):,} stations")
    print(region_metrics.to_string(index=False))

    print("\n4. Creating figures")
    create_figures(pairs, station_metrics, region_metrics)

    print("\n5. Outputs")
    for path in [
        PAIRS_FILE,
        STATION_METRICS_FILE,
        REGION_METRICS_FILE,
        SEASON_METRICS_FILE,
        SENSITIVITY_FILE,
        COMPARISON_FILE,
        FIG_ADV / "fig46_chirps_ideam_station_scatter.png",
        FIG_ADV / "fig46_chirps_ideam_station_metrics_map.png",
        FIG_ADV / "fig46_chirps_ideam_station_bias_by_month.png",
        FIG_ADV / "fig46_chirps_ideam_station_validation_summary.png",
    ]:
        print(f"  Saved: {path}")

    print("\nSUCCESS CRITERIA SUMMARY")
    print(f"  Period common: {common_start} to {common_end}")
    for _, row in region_metrics.iterrows():
        print(
            f"  {row['project_region']}: {int(row['n_stations'])} stations, "
            f"median r={row['median_r']:.2f}, median RMSE={row['median_rmse_mm']:.1f} mm, "
            f"median bias={row['median_bias_mm']:.1f} mm"
        )
    print("\nPROCESS COMPLETED.")


if __name__ == "__main__":
    main()

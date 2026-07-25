"""
Script 35: CHIRPS-IDEAM validation metrics for Hydrology submission.

This script formalizes the precipitation-observation validation layer needed
for a Hydrology-oriented manuscript. It does not modify the main dataset.

Outputs
-------
outputs/tables/advanced/chirps_ideam_validation_metrics_by_region_season.csv
outputs/tables/advanced/chirps_ideam_pixel_metrics.csv
outputs/figures/advanced/fig35_chirps_ideam_validation_metrics.png
"""

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, IDEAM_DIR, REGIONS_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

IDEAM_FILE = IDEAM_DIR / "prcp_mes_acum_1981_2023.nc"
CHIRPS_CLIM = DATA_PROCESSED / "chirps_climatology.nc"
CHIRPS_ANOM = DATA_PROCESSED / "chirps_anomaly_colombia.nc"
REGIONS_FILE = REGIONS_DIR / "regions_andes_orinoquia.geojson"

TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV.mkdir(parents=True, exist_ok=True)
FIG_ADV.mkdir(parents=True, exist_ok=True)


def season_from_month(month):
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def calc_metrics(obs, sim):
    """Metrics with IDEAM gridded product as reference and CHIRPS as evaluated product."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(sim) & (obs >= 0) & (sim >= 0)
    obs = obs[valid]
    sim = sim[valid]
    if len(obs) < 30:
        return None
    err = sim - obs
    corr = np.corrcoef(obs, sim)[0, 1] if np.std(obs) > 0 and np.std(sim) > 0 else np.nan
    rmse = np.sqrt(np.mean(err**2))
    mae = np.mean(np.abs(err))
    bias = np.mean(err)
    pbias = 100 * np.sum(err) / np.sum(obs) if np.sum(obs) != 0 else np.nan
    nrmse = 100 * rmse / np.mean(obs) if np.mean(obs) != 0 else np.nan
    return {
        "n_pairs": int(len(obs)),
        "r": round(float(corr), 4),
        "rmse_mm_month": round(float(rmse), 2),
        "mae_mm_month": round(float(mae), 2),
        "bias_chirps_minus_ideam_mm_month": round(float(bias), 2),
        "pbias_percent": round(float(pbias), 2),
        "nrmse_percent": round(float(nrmse), 2),
        "mean_ideam_mm_month": round(float(np.mean(obs)), 2),
        "mean_chirps_mm_month": round(float(np.mean(sim)), 2),
    }


def main():
    print("=" * 70)
    print("SCRIPT 35: CHIRPS-IDEAM VALIDATION METRICS")
    print("=" * 70)

    print("\n1. Loading data")
    ideam_ds = xr.open_dataset(IDEAM_FILE)
    chirps_clim = xr.open_dataset(CHIRPS_CLIM)
    chirps_anom = xr.open_dataset(CHIRPS_ANOM)
    regions = gpd.read_file(REGIONS_FILE).to_crs("EPSG:4326")

    ideam = ideam_ds["prcp"].sortby("time").sel(time=slice("1981-01-01", "2023-12-01"))
    common_time = ideam.time.values
    print(f"  IDEAM: {ideam.shape}, {pd.to_datetime(common_time[0]).date()} to {pd.to_datetime(common_time[-1]).date()}")

    print("\n2. Reconstructing CHIRPS monthly rainfall and regridding to IDEAM")
    chirps_clim_aligned = chirps_clim["precip_mean"].sel(
        month=chirps_anom["month"].sel(time=common_time)
    )
    chirps_anom_aligned = chirps_anom["precip_anomaly"].sel(time=common_time)
    chirps_raw = chirps_anom_aligned * chirps_clim_aligned + chirps_clim_aligned
    chirps_regrid = chirps_raw.interp(
        latitude=ideam.lat.values,
        longitude=ideam.lon.values,
        method="linear",
    ).rename({"latitude": "lat", "longitude": "lon"})
    print(f"  CHIRPS regridded: {chirps_regrid.shape}")

    print("\n3. Assigning IDEAM grid cells to Andes/Orinoquia")
    lon2d, lat2d = np.meshgrid(ideam.lon.values, ideam.lat.values)
    points = gpd.GeoDataFrame(
        {
            "cell_id": np.arange(lon2d.size),
            "lon": lon2d.ravel(),
            "lat": lat2d.ravel(),
        },
        geometry=gpd.points_from_xy(lon2d.ravel(), lat2d.ravel()),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, regions[["region", "geometry"]], how="left", predicate="within")
    region_grid = joined.sort_values("cell_id")["region"].to_numpy().reshape(lon2d.shape)
    assigned = pd.Series(region_grid.ravel()).value_counts(dropna=True).to_dict()
    print(f"  Assigned grid cells: {assigned}")

    ideam_vals = ideam.values
    chirps_vals = chirps_regrid.values
    months = pd.to_datetime(common_time).month
    seasons = np.array([season_from_month(m) for m in months])

    print("\n4. Computing pooled validation metrics")
    rows = []
    regions_to_eval = ["Colombia", "Andes", "Orinoquia"]
    periods = ["Annual", "DJF", "MAM", "JJA", "SON"]
    for region in regions_to_eval:
        if region == "Colombia":
            spatial_mask = np.isfinite(np.nanmean(ideam_vals, axis=0))
        else:
            spatial_mask = region_grid == region
        n_cells = int(np.sum(spatial_mask))
        if n_cells == 0:
            continue
        flat_mask = spatial_mask.ravel()
        obs_region = ideam_vals.reshape(len(common_time), -1)[:, flat_mask]
        sim_region = chirps_vals.reshape(len(common_time), -1)[:, flat_mask]
        for period in periods:
            time_mask = np.ones(len(common_time), dtype=bool) if period == "Annual" else seasons == period
            obs = obs_region[time_mask, :]
            sim = sim_region[time_mask, :]
            metrics = calc_metrics(obs.ravel(), sim.ravel())
            if metrics is None:
                continue
            metrics.update({
                "region": region,
                "season": period,
                "n_grid_cells": n_cells,
                "bias_definition": "CHIRPS minus IDEAM",
            })
            rows.append(metrics)

    metrics_df = pd.DataFrame(rows)
    ordered_cols = [
        "region", "season", "n_grid_cells", "n_pairs", "r",
        "rmse_mm_month", "mae_mm_month",
        "bias_chirps_minus_ideam_mm_month", "pbias_percent",
        "nrmse_percent", "mean_ideam_mm_month", "mean_chirps_mm_month",
        "bias_definition",
    ]
    metrics_df = metrics_df[ordered_cols]
    out_metrics = TAB_ADV / "chirps_ideam_validation_metrics_by_region_season.csv"
    metrics_df.to_csv(out_metrics, index=False)
    print(f"  Saved: {out_metrics}")
    print(metrics_df.to_string(index=False))

    print("\n5. Computing pixel-level annual metrics")
    pixel_rows = []
    for i, lat in enumerate(ideam.lat.values):
        for j, lon in enumerate(ideam.lon.values):
            region = region_grid[i, j]
            if not isinstance(region, str):
                continue
            metrics = calc_metrics(ideam_vals[:, i, j], chirps_vals[:, i, j])
            if metrics is None:
                continue
            metrics.update({"region": region, "lat": lat, "lon": lon})
            pixel_rows.append(metrics)
    pixel_df = pd.DataFrame(pixel_rows)
    out_pixels = TAB_ADV / "chirps_ideam_pixel_metrics.csv"
    pixel_df.to_csv(out_pixels, index=False)
    print(f"  Saved: {out_pixels} ({len(pixel_df)} cells)")

    print("\n6. Creating summary figure")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=False)
    plot_df = metrics_df[metrics_df["region"].isin(["Andes", "Orinoquia"])].copy()
    xlabels = [f"{r}\n{s}" for r, s in zip(plot_df["region"], plot_df["season"])]
    x = np.arange(len(plot_df))

    axes[0].bar(x, plot_df["r"], color="#3b7ea1")
    axes[0].axhline(0, color="0.3", linewidth=0.8)
    axes[0].set_ylabel("Pearson r")
    axes[0].set_title("Temporal agreement")

    axes[1].bar(x, plot_df["rmse_mm_month"], color="#d99058")
    axes[1].set_ylabel("RMSE (mm/month)")
    axes[1].set_title("Error magnitude")

    axes[2].bar(x, plot_df["pbias_percent"], color="#6f9e63")
    axes[2].axhline(0, color="0.3", linewidth=0.8)
    axes[2].set_ylabel("PBIAS (%)")
    axes[2].set_title("Relative bias")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=60, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("CHIRPS vs IDEAM gridded reference by region and season", fontweight="bold")
    plt.tight_layout()
    out_fig = FIG_ADV / "fig35_chirps_ideam_validation_metrics.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_fig}")

    print("\nPROCESS COMPLETED.")


if __name__ == "__main__":
    main()

"""Generate paper-ready CHIRPS climatology and ENSO anomaly maps.

The goal is to add a visual layer similar to CHIRPS validation papers:
seasonal/monthly precipitation fields over the study region, plus spatial
standardized anomaly composites. This script does not modify processed inputs.
"""

from pathlib import Path
import sys
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import xarray as xr

try:
    from shapely import contains_xy
except Exception:  # pragma: no cover - compatibility fallback
    contains_xy = None
from shapely.geometry import Point
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, REGIONS_DIR, SHAPEFILES_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

PAPER_DIR = FIGURES_DIR / "paper"
ADV_DIR = FIGURES_DIR / "advanced"
TAB_ADV = TABLES_DIR / "advanced"
PAPER_DIR.mkdir(parents=True, exist_ok=True)
ADV_DIR.mkdir(parents=True, exist_ok=True)
TAB_ADV.mkdir(parents=True, exist_ok=True)

SEASONS = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def add_boundaries(ax, regions, departments=None):
    if departments is not None:
        departments.boundary.plot(ax=ax, color="#b8b8b8", linewidth=0.25, alpha=0.9)
        departments.dissolve().boundary.plot(ax=ax, color="#222222", linewidth=0.6)
    colors = {"Andes": "#1f77b4", "Orinoquia": "#8c2d62"}
    for _, row in regions.iterrows():
        color = colors.get(str(row["region"]), "black")
        gpd.GeoDataFrame([row], geometry="geometry", crs=regions.crs).boundary.plot(
            ax=ax, color=color, linewidth=1.2
        )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.tick_params(labelsize=7)
    ax.set_xlim(-79.8, -66.6)
    ax.set_ylim(-4.6, 13.0)


def region_mask(region_geom, lon2d, lat2d):
    if contains_xy is not None:
        return contains_xy(region_geom, lon2d, lat2d)
    prepared = prep(region_geom)
    flat = [prepared.contains(Point(float(x), float(y))) for x, y in zip(lon2d.ravel(), lat2d.ravel())]
    return np.asarray(flat, dtype=bool).reshape(lon2d.shape)


def main():
    print("=" * 70)
    print("SPATIAL CLIMATOLOGY AND ENSO ANOMALY MAPS")
    print("=" * 70)

    clim = xr.open_dataset(DATA_PROCESSED / "chirps_climatology.nc")
    anom = xr.open_dataset(DATA_PROCESSED / "chirps_anomaly_colombia.nc")
    df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
    df["time"] = pd.to_datetime(df["time"])
    df["season"] = df["time"].dt.month.map(
        lambda m: "DJF" if m in [12, 1, 2] else "MAM" if m in [3, 4, 5] else "JJA" if m in [6, 7, 8] else "SON"
    )
    df = df.set_index("time")

    regions = gpd.read_file(REGIONS_DIR / "regions_andes_orinoquia.geojson").to_crs("EPSG:4326")
    departments = gpd.read_file(SHAPEFILES_DIR / "departamento.shp")
    if departments.crs is None:
        departments = departments.set_crs("EPSG:4326")
    departments = departments.to_crs("EPSG:4326")
    lons = clim.longitude.values
    lats = clim.latitude.values
    lon2d, lat2d = np.meshgrid(lons, lats)
    extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
    country_mask = region_mask(departments.geometry.unary_union, lon2d, lat2d)

    pr_mean = clim["precip_mean"]
    seasonal_pr = {}
    for season, months in SEASONS.items():
        data = pr_mean.sel(month=months).mean("month").values
        seasonal_pr[season] = np.where(country_mask, data, np.nan)

    aligned = df.reindex(pd.to_datetime(anom.time.values))
    anom_values = anom["precip_anomaly"].values
    anomaly_diff = {}
    anomaly_nino = {}
    anomaly_nina = {}
    for season in SEASONS:
        s_mask = aligned["season"].values == season
        nino = (aligned["oni"].values >= 0.5) & s_mask
        nina = (aligned["oni"].values <= -0.5) & s_mask
        anomaly_nino[season] = np.where(country_mask, np.nanmean(anom_values[nino], axis=0), np.nan)
        anomaly_nina[season] = np.where(country_mask, np.nanmean(anom_values[nina], axis=0), np.nan)
        anomaly_diff[season] = anomaly_nino[season] - anomaly_nina[season]
        print(f"{season}: El Nino months={int(nino.sum())}, La Nina months={int(nina.sum())}")

    # Main figure: seasonal precipitation and ENSO anomaly contrast.
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.5), constrained_layout=True)
    precip_vals = np.concatenate([v.ravel() for v in seasonal_pr.values()])
    pmax = float(np.nanpercentile(precip_vals, 98))
    diff_vals = np.concatenate([v.ravel() for v in anomaly_diff.values()])
    amax = max(0.6, float(np.nanpercentile(np.abs(diff_vals), 98)))

    for col, season in enumerate(SEASONS):
        ax = axes[0, col]
        im1 = ax.imshow(
            seasonal_pr[season],
            origin="lower",
            extent=extent,
            cmap="YlGnBu",
            vmin=0,
            vmax=pmax,
            aspect="auto",
        )
        add_boundaries(ax, regions, departments)
        ax.set_title(f"{season} mean precipitation", fontsize=10, fontweight="bold")

        ax = axes[1, col]
        im2 = ax.imshow(
            anomaly_diff[season],
            origin="lower",
            extent=extent,
            cmap="RdBu",
            norm=TwoSlopeNorm(vmin=-amax, vcenter=0, vmax=amax),
            aspect="auto",
        )
        add_boundaries(ax, regions, departments)
        ax.set_title(f"{season} El Nino - La Nina anomaly", fontsize=10, fontweight="bold")

    cb1 = fig.colorbar(im1, ax=axes[0, :], orientation="horizontal", shrink=0.75, pad=0.04)
    cb1.set_label("CHIRPS mean precipitation (mm/month), 1981-2010")
    cb2 = fig.colorbar(im2, ax=axes[1, :], orientation="horizontal", shrink=0.75, pad=0.04)
    cb2.set_label("Standardized precipitation anomaly difference (z)")
    fig.suptitle("Seasonal CHIRPS Climatology and ENSO Anomaly Contrasts", fontsize=13, fontweight="bold")
    main_out = PAPER_DIR / "fig3_spatial_climatology_anomaly_maps.png"
    fig.savefig(main_out, dpi=300, bbox_inches="tight")
    legacy_out = PAPER_DIR / "fig05_spatial_climatology_enso_seasonal.png"
    fig.savefig(legacy_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {main_out}")
    print(f"Saved: {legacy_out}")

    # Supplementary monthly climatology, closer to the reference article style.
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 10), constrained_layout=True)
    for idx, ax in enumerate(axes.flat, start=1):
        data = np.where(country_mask, pr_mean.sel(month=idx).values, np.nan)
        im = ax.imshow(data, origin="lower", extent=extent, cmap="YlGnBu", vmin=0, vmax=pmax, aspect="auto")
        add_boundaries(ax, regions, departments)
        ax.set_title(MONTH_NAMES[idx - 1], fontsize=10, fontweight="bold")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.72, pad=0.04)
    cb.set_label("CHIRPS mean precipitation (mm/month), 1981-2010")
    fig.suptitle("Monthly CHIRPS Precipitation Climatology", fontsize=14, fontweight="bold")
    monthly_out = ADV_DIR / "figS24_monthly_chirps_climatology_maps.png"
    fig.savefig(monthly_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {monthly_out}")

    # Regional summary table for text and captions.
    rows = []
    masks = {}
    for _, row in regions.iterrows():
        masks[str(row["region"])] = region_mask(row.geometry, lon2d, lat2d)

    for region, mask in masks.items():
        for season in SEASONS:
            rows.append(
                {
                    "region": region,
                    "season": season,
                    "mean_precip_mm_month": float(np.nanmean(np.where(mask, seasonal_pr[season], np.nan))),
                    "nino_mean_anomaly_z": float(np.nanmean(np.where(mask, anomaly_nino[season], np.nan))),
                    "nina_mean_anomaly_z": float(np.nanmean(np.where(mask, anomaly_nina[season], np.nan))),
                    "nino_minus_nina_anomaly_z": float(np.nanmean(np.where(mask, anomaly_diff[season], np.nan))),
                }
            )
    summary = pd.DataFrame(rows)
    table_out = TAB_ADV / "spatial_climatology_anomaly_map_summary.csv"
    summary.to_csv(table_out, index=False)
    print(f"Saved: {table_out}")

    clim.close()
    anom.close()
    print("Done.")


if __name__ == "__main__":
    main()

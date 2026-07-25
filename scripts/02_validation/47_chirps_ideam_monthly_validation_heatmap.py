"""
47_chirps_ideam_monthly_validation_heatmap.py
==============================================
Compute monthly validation metrics for CHIRPS vs IDEAM references
(Andes / Orinoquia, station point-pixel and gridded reference).
Generate heatmap figure and summary tables.

Outputs:
  outputs/tables/advanced/chirps_ideam_monthly_validation_metrics.csv
  outputs/figures/advanced/fig47_chirps_ideam_monthly_validation_heatmap.png
  outputs/figures/advanced/fig47_chirps_ideam_monthly_validation_heatmap.pdf
  outputs/figures/advanced/fig47_chirps_ideam_monthly_validation_heatmap_compact.png

Rule: Colors represent relative performance within each metric and validation group,
not absolute comparability across different metrics.
"""

from __future__ import annotations

import os, sys, warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("C:/Users/Karen/Documents/enso_colombia_paper")
PAPER1 = ROOT / "enso_paper_1_hidrologia"

STATION_PAIRS = (
    ROOT / "data/processed/chirps_ideam_station_pairs_monthly.csv"
)
IDEAM_GRIDDED_NC = ROOT / "data/raw/IDEAM/prcp_mes_acum_1981_2023.nc"
REGIONS_GEOJSON = ROOT / "data/raw/regions/regions_andes_orinoquia.geojson"
CHIRPS_CLIM = (
    PAPER1 / "data/processed/chirps_climatology.nc"
)
CHIRPS_ANOM = (
    PAPER1 / "data/processed/chirps_anomaly_colombia.nc"
)
OUT_DIR = PAPER1 / "outputs"
TABLE_DIR = OUT_DIR / "tables/main"
FIG_DIR = OUT_DIR / "figures/supplement/S1_S3_validation"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _kge(obs, sim):
    """Kling-Gupta Efficiency (Kling et al. 2012)."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if len(obs) < 3:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / np.std(obs) if np.std(obs) > 0 else np.nan
    beta = np.mean(sim) / np.mean(obs) if np.mean(obs) != 0 else np.nan
    return 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def monthly_metrics(df, obs_col, sim_col, month_col="month"):
    """Compute per-month metrics from a DataFrame."""
    rows = []
    for m in range(1, 13):
        sub = df[df[month_col] == m]
        if len(sub) < 5:
            continue
        o, s = sub[obs_col].values, sub[sim_col].values
        mask = np.isfinite(o) & np.isfinite(s)
        o, s = o[mask], s[mask]
        n = len(o)
        if n < 5:
            continue
        r = np.corrcoef(o, s)[0, 1]
        rho = pd.Series(o).corr(pd.Series(s), method="spearman")
        rmse = np.sqrt(np.mean((o - s) ** 2))
        mae = np.mean(np.abs(o - s))
        bias = np.mean(s - o)
        pbias = 100.0 * np.sum(s - o) / np.sum(o) if np.sum(o) != 0 else np.nan
        rows.append({
            "month": m, "month_name": MONTH_NAMES[m - 1],
            "n_valid_pairs": n, "pearson_r": r, "spearman_rho": rho,
            "rmse_mm_month": rmse, "mae_mm_month": mae,
            "bias_mm_month": bias, "pbias_percent": pbias,
            "kge": _kge(o, s),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Station point-pixel validation (monthly metrics)
# ---------------------------------------------------------------------------
print("1. Loading station-pixel pairs ...")
pairs = pd.read_csv(STATION_PAIRS, parse_dates=["date"])
pairs["month"] = pairs["date"].dt.month
pairs = pairs[pairs["quality_flag"] == "valid"]

period_station_start = str(pairs["date"].min().date())
period_station_end = str(pairs["date"].max().date())
print(f"   Period: {period_station_start} to {period_station_end}")
print(f"   Pairs: {len(pairs):,}")

station_monthly = []
for region in ["Andes", "Orinoquia"]:
    sub = pairs[pairs["project_region"] == region]
    print(f"   {region}: {sub['station_id'].nunique()} stations, {len(sub):,} pairs")
    mets = monthly_metrics(sub, "ideam_precip_mm", "chirps_precip_mm")
    mets["validation_source"] = "IDEAM stations (point-pixel)"
    mets["region"] = region
    n_stations_monthly = (
        sub.groupby("month")["station_id"].nunique().reindex(range(1, 13), fill_value=0)
    )
    mets["n_stations"] = mets["month"].map(n_stations_monthly)
    mets["period_start"] = period_station_start
    mets["period_end"] = period_station_end
    station_monthly.append(mets)

df_station_monthly = pd.concat(station_monthly, ignore_index=True)

# ---------------------------------------------------------------------------
# 2. IDEAM gridded reference (monthly metrics by region)
# ---------------------------------------------------------------------------
print("\n2. Loading IDEAM gridded reference + CHIRPS climatology ...")
ds_grid = xr.open_dataset(IDEAM_GRIDDED_NC)
ds_chirps = xr.open_dataset(CHIRPS_CLIM)

# Extract CHIRPS monthly climatology data (mean precip)
# We need to compute CHIRPS monthly precip from climatology or anomaly file
# Instead, use the pairs file which already has chirps_precip_mm matched in space
# For gridded: load CHIRPS raw monthly data and IDEAM gridded, mask by region

# Load regional masks
import json
with open(REGIONS_GEOJSON) as f:
    regions_geo = json.load(f)

# Build region masks on the IDEAM gridded grid
from shapely.geometry import shape, Point
import numpy as np

for feature in regions_geo["features"]:
    name = feature["properties"].get("region", "")
    if "Andes" in name:
        andes_poly = shape(feature["geometry"])
    elif "Orinoquia" in name or "Orinoqui" in name:
        orinoquia_poly = shape(feature["geometry"])

# Build mask on IDEAM gridded lat/lon grid
lat_g = ds_grid.lat.values
lon_g = ds_grid.lon.values
mask_andes_g = np.zeros((len(lat_g), len(lon_g)), dtype=bool)
mask_orinoquia_g = np.zeros((len(lat_g), len(lon_g)), dtype=bool)
for i, la in enumerate(lat_g):
    for j, lo in enumerate(lon_g):
        pt = Point(lo, la)
        if andes_poly.contains(pt):
            mask_andes_g[i, j] = True
        if orinoquia_poly.contains(pt):
            mask_orinoquia_g[i, j] = True

# Extract region-mean time series from IDEAM gridded
prcp_grid = ds_grid["prcp"].values  # time x lat x lon
times_grid = pd.to_datetime(ds_grid.time.values)

# CHIRPS gridded: use climatology to reconstruct approximate monthly totals
# for the gridded comparison. Since we need CHIRPS on the IDEAM grid,
# we resample or use the pre-computed CHIRPS anomaly/clim files.
# Alternative: use the pairs file aggregated spatially.
# For the gridded comparison, we compute CHIRPS regional means from the
# pre-processed climatology (mean monthly precip) and compare with
# IDEAM gridded regional means.

# Compute IDEAM gridded regional means
ideam_andes_ts = np.nanmean(prcp_grid[:, mask_andes_g], axis=1)
ideam_orinoquia_ts = np.nanmean(prcp_grid[:, mask_orinoquia_g], axis=1)

# Compute CHIRPS regional climatological means from the climatology file
chirps_mean = ds_chirps["precip_mean"].values  # month x lat x lon
chirps_lat = ds_chirps.latitude.values
chirps_lon = ds_chirps.longitude.values

# Build masks on CHIRPS grid
mask_andes_c = np.zeros((len(chirps_lat), len(chirps_lon)), dtype=bool)
mask_orinoquia_c = np.zeros((len(chirps_lat), len(chirps_lon)), dtype=bool)
for i, la in enumerate(chirps_lat):
    for j, lo in enumerate(chirps_lon):
        pt = Point(lo, la)
        if andes_poly.contains(pt):
            mask_andes_c[i, j] = True
        if orinoquia_poly.contains(pt):
            mask_orinoquia_c[i, j] = True

# CHIRPS monthly climatology by region (12 months)
chirps_andes_clim = np.array([
    np.nanmean(chirps_mean[m, :, :][mask_andes_c]) for m in range(12)
])
chirps_orinoquia_clim = np.array([
    np.nanmean(chirps_mean[m, :, :][mask_orinoquia_c]) for m in range(12)
])

# For gridded comparison, we need actual monthly values, not just climatology.
if CHIRPS_ANOM.exists():
    ds_anom = xr.open_dataset(CHIRPS_ANOM)
    chirps_anom = ds_anom["precip_anomaly"].values  # time x lat x lon
    chirps_times = pd.to_datetime(ds_anom.time.values)

    # Reconstruct: precip = anomaly * std + mean
    chirps_std = ds_chirps["precip_std"].values  # month x lat x lon

    # Compute CHIRPS monthly regional series
    chirps_andes_series = []
    chirps_orinoquia_series = []
    chirps_dates = []
    for t_idx in range(len(chirps_times)):
        dt = chirps_times[t_idx]
        if dt < pd.Timestamp("1981-01-01") or dt > pd.Timestamp("2023-12-31"):
            continue
        m = dt.month - 1
        anom_slice = chirps_anom[t_idx, :, :]
        std_slice = chirps_std[m, :, :]
        mean_slice = chirps_mean[m, :, :]
        precip_slice = anom_slice * std_slice + mean_slice

        chirps_andes_series.append(np.nanmean(precip_slice[mask_andes_c]))
        chirps_orinoquia_series.append(np.nanmean(precip_slice[mask_orinoquia_c]))
        chirps_dates.append(dt)

    chirps_andes_series = np.array(chirps_andes_series)
    chirps_orinoquia_series = np.array(chirps_orinoquia_series)
    chirps_dates = pd.DatetimeIndex(chirps_dates)

    # Align IDEAM gridded with CHIRPS dates
    df_gridded_andes = pd.DataFrame({
        "date": chirps_dates,
        "month": chirps_dates.month,
        "chirps_precip_mm": chirps_andes_series,
    })
    df_gridded_orinoquia = pd.DataFrame({
        "date": chirps_dates,
        "month": chirps_dates.month,
        "chirps_precip_mm": chirps_orinoquia_series,
    })
    # Map IDEAM gridded values to matching dates
    ideam_date_map = {str(t.date()): v for t, v in zip(times_grid, ideam_andes_ts)}
    df_gridded_andes["ideam_precip_mm"] = df_gridded_andes["date"].apply(
        lambda d: ideam_date_map.get(str(d.date()), np.nan)
    )
    ideam_date_map_o = {str(t.date()): v for t, v in zip(times_grid, ideam_orinoquia_ts)}
    df_gridded_orinoquia["ideam_precip_mm"] = df_gridded_orinoquia["date"].apply(
        lambda d: ideam_date_map_o.get(str(d.date()), np.nan)
    )

    gridded_period_start = str(chirps_dates.min().date())
    gridded_period_end = str(chirps_dates.max().date())

    gridded_monthly = []
    for region, df_reg in [("Andes", df_gridded_andes), ("Orinoquia", df_gridded_orinoquia)]:
        valid = df_reg.dropna(subset=["ideam_precip_mm", "chirps_precip_mm"])
        print(f"   Gridded {region}: {len(valid)} valid monthly pairs")
        mets = monthly_metrics(valid, "ideam_precip_mm", "chirps_precip_mm")
        mets["validation_source"] = "IDEAM gridded reference"
        mets["region"] = region
        mets["n_stations"] = np.nan  # gridded has no station count
        mets["period_start"] = gridded_period_start
        mets["period_end"] = gridded_period_end
        gridded_monthly.append(mets)

    df_gridded_monthly = pd.concat(gridded_monthly, ignore_index=True)
    ds_anom.close()
else:
    print("   WARNING: CHIRPS anomaly file not found, skipping gridded comparison")
    df_gridded_monthly = pd.DataFrame()

ds_grid.close()
ds_chirps.close()

# ---------------------------------------------------------------------------
# 3. Combine & save
# ---------------------------------------------------------------------------
df_all = pd.concat([df_station_monthly, df_gridded_monthly], ignore_index=True)

# Reorder columns
col_order = [
    "validation_source", "region", "month", "month_name",
    "n_valid_pairs", "n_stations",
    "pearson_r", "spearman_rho",
    "rmse_mm_month", "mae_mm_month",
    "bias_mm_month", "pbias_percent", "kge",
    "period_start", "period_end",
]
df_all = df_all[[c for c in col_order if c in df_all.columns]]

csv_path = TABLE_DIR / "chirps_ideam_monthly_validation_metrics.csv"
df_all.to_csv(csv_path, index=False)
print(f"\n3. Saved: {csv_path}")
print(f"   Rows: {len(df_all)}")

# ---------------------------------------------------------------------------
# 4. Heatmap figure
# ---------------------------------------------------------------------------
print("\n4. Generating heatmap figure ...")

METRICS_PLOT = ["pearson_r", "rmse_mm_month", "mae_mm_month", "pbias_percent"]
METRIC_LABELS = {
    "pearson_r": "Pearson r",
    "rmse_mm_month": "RMSE (mm/mo)",
    "mae_mm_month": "MAE (mm/mo)",
    "pbias_percent": "PBIAS (%)",
}
# Direction: True = higher is better, False = lower is better
METRIC_DIRECTION = {
    "pearson_r": "higher",
    "rmse_mm_month": "lower",
    "mae_mm_month": "lower",
    "pbias_percent": "lower",
}

SOURCES = [
    "IDEAM stations (point-pixel)",
    "IDEAM gridded reference",
]
REGIONS = ["Andes", "Orinoquia"]

fig, axes = plt.subplots(
    4, len(METRICS_PLOT),
    figsize=(len(METRICS_PLOT) * 3.8, 11),
    gridspec_kw={"height_ratios": [1, 1, 1, 1]},
)
fig.patch.set_facecolor("white")

panel_labels = ["a", "b", "c", "d"]
panel_idx = 0

for row_idx, (source, region) in enumerate(
    [(s, r) for s in SOURCES for r in REGIONS]
):
    sub = df_all[
        (df_all["validation_source"] == source)
        & (df_all["region"] == region)
    ]
    if sub.empty:
        print(f"   Skipping empty: {source} / {region}")
        continue

    for col_idx, metric in enumerate(METRICS_PLOT):
        ax = axes[row_idx, col_idx]
        vals = sub.set_index("month")[metric].reindex(range(1, 13))

        # Determine color direction
        direction = METRIC_DIRECTION[metric]
        if direction == "higher":
            vmin, vmax = vals.min(), vals.max()
        else:
            vmin, vmax = vals.max(), vals.min()  # invert for color

        cmap = plt.cm.RdYlBu_r if direction == "higher" else plt.cm.RdYlBu

        # Create color normalization per metric (within this source-region)
        norm = Normalize(vmin=vals.min(), vmax=vals.max())

        # Draw cells
        for i, (m, val) in enumerate(vals.items()):
            if pd.notna(val):
                # Determine color relative position
                if direction == "higher":
                    color_pos = (val - vals.min()) / (vals.max() - vals.min()) if vals.max() > vals.min() else 0.5
                else:
                    color_pos = 1.0 - (val - vals.min()) / (vals.max() - vals.min()) if vals.max() > vals.min() else 0.5
                color = cmap(color_pos)
                ax.add_patch(plt.Rectangle((i, 0), 1, 1, facecolor=color, edgecolor="white", linewidth=1.5))
                # Format value
                if metric == "pearson_r":
                    txt = f"{val:.2f}"
                elif metric == "pbias_percent":
                    txt = f"{val:.0f}"
                else:
                    txt = f"{val:.0f}"
                ax.text(i + 0.5, 0.5, txt, ha="center", va="center",
                        fontsize=8.5, fontweight="bold",
                        color="white" if abs(color_pos - 0.5) > 0.35 else "black")

        ax.set_xlim(0, 12)
        ax.set_ylim(0, 1)
        ax.set_xticks(np.arange(12) + 0.5)
        ax.set_xticklabels(MONTH_NAMES, fontsize=8, rotation=45, ha="right")
        ax.set_yticks([])
        ax.tick_params(left=False)

        # Panel label
        if col_idx == 0:
            ax.text(-0.18, 0.5, panel_labels[panel_idx],
                    transform=ax.transAxes, fontsize=13, fontweight="bold",
                    va="center", ha="right")
            panel_idx += 1

        # Column title (metric name) on top row
        if row_idx == 0:
            ax.set_title(METRIC_LABELS[metric], fontsize=10, fontweight="bold", pad=10)

        # Row label (source + region)
        if col_idx == 0:
            label = f"{region} — stations" if "station" in source.lower() else f"{region} — gridded"
            ax.set_ylabel(label, fontsize=9, fontweight="bold", labelpad=20)
            ax.yaxis.set_label_position("left")

plt.tight_layout(pad=2.0)
png_path = FIG_DIR / "fig47_chirps_ideam_monthly_validation_heatmap.png"
pdf_path = FIG_DIR / "fig47_chirps_ideam_monthly_validation_heatmap.pdf"
fig.savefig(png_path, dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"   Saved: {png_path}")
print(f"   Saved: {pdf_path}")

# ---------------------------------------------------------------------------
# 5. Compact version (Pearson r only, 4 rows x 12 columns)
# ---------------------------------------------------------------------------
print("\n5. Generating compact figure (Pearson r only) ...")
fig2, ax2 = plt.subplots(figsize=(14, 4.5))
fig2.patch.set_facecolor("white")

compact_data = {}
for source in SOURCES:
    for region in REGIONS:
        sub = df_all[
            (df_all["validation_source"] == source)
            & (df_all["region"] == region)
        ]
        if sub.empty:
            continue
        key = f"{region} — {'stations' if 'station' in source.lower() else 'gridded'}"
        compact_data[key] = sub.set_index("month")["pearson_r"].reindex(range(1, 13))

row_labels = list(compact_data.keys())
n_rows = len(row_labels)
cmap2 = plt.cm.RdYlBu_r

for ri, key in enumerate(row_labels):
    vals = compact_data[key]
    vmin_all = min(v.min() for v in compact_data.values())
    vmax_all = max(v.max() for v in compact_data.values())
    for ci, (m, val) in enumerate(vals.items()):
        if pd.notna(val):
            color_pos = (val - vmin_all) / (vmax_all - vmin_all) if vmax_all > vmin_all else 0.5
            color = cmap2(color_pos)
            ax2.add_patch(plt.Rectangle((ci, n_rows - 1 - ri), 1, 1,
                          facecolor=color, edgecolor="white", linewidth=2))
            ax2.text(ci + 0.5, n_rows - 1 - ri + 0.5, f"{val:.2f}",
                     ha="center", va="center", fontsize=10, fontweight="bold",
                     color="white" if abs(color_pos - 0.5) > 0.3 else "black")

ax2.set_xlim(0, 12)
ax2.set_ylim(0, n_rows)
ax2.set_xticks(np.arange(12) + 0.5)
ax2.set_xticklabels(MONTH_NAMES, fontsize=11, fontweight="bold")
ax2.set_yticks(np.arange(n_rows) + 0.5)
ax2.set_yticklabels(row_labels, fontsize=11, fontweight="bold")
ax2.set_title("CHIRPS vs IDEAM — Monthly Pearson r by region and validation source",
              fontsize=13, fontweight="bold", pad=15)
ax2.tick_params(left=False, bottom=False)

# Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap2, norm=Normalize(vmin=vmin_all, vmax=vmax_all))
sm.set_array([])
cbar = fig2.colorbar(sm, ax=ax2, shrink=0.6, aspect=30, pad=0.02)
cbar.set_label("Pearson r", fontsize=11, fontweight="bold")

compact_png = FIG_DIR / "fig47_chirps_ideam_monthly_validation_heatmap_compact.png"
fig2.savefig(compact_png, dpi=400, bbox_inches="tight", facecolor="white")
plt.close(fig2)
print(f"   Saved: {compact_png}")

# ---------------------------------------------------------------------------
# 6. Quick diagnostic print
# ---------------------------------------------------------------------------
print("\n6. Monthly Pearson r summary:")
for source in SOURCES:
    for region in REGIONS:
        sub = df_all[
            (df_all["validation_source"] == source)
            & (df_all["region"] == region)
        ]
        if sub.empty:
            continue
        best = sub.loc[sub["pearson_r"].idxmax()]
        worst = sub.loc[sub["pearson_r"].idxmin()]
        src_label = "stations" if "station" in source.lower() else "gridded"
        print(f"   {region} ({src_label}): "
              f"best={best['month_name']} r={best['pearson_r']:.3f}, "
              f"worst={worst['month_name']} r={worst['pearson_r']:.3f}")

print("\nDone.")

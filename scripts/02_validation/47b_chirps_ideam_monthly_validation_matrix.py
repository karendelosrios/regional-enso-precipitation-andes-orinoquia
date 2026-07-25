"""
47b_chirps_ideam_monthly_validation_matrix.py
===============================================
Confusion-matrix-style heatmap for CHIRPS vs IDEAM monthly
Pearson correlation by region and validation source.
Saves directly to Paper 1 outputs/figures/main/.
"""

from __future__ import annotations

import os, sys, warnings
import numpy as np
import pandas as pd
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

STATION_PAIRS = ROOT / "data/processed/chirps_ideam_station_pairs_monthly.csv"
IDEAM_GRIDDED_NC = ROOT / "data/raw/IDEAM/prcp_mes_acum_1981_2023.nc"
REGIONS_GEOJSON = ROOT / "data/raw/regions/regions_andes_orinoquia.geojson"
CHIRPS_CLIM = PAPER1 / "data/processed/chirps_climatology.nc"
CHIRPS_ANOM = PAPER1 / "data/processed/chirps_anomaly_colombia.nc"

FIG_DIR = PAPER1 / "outputs/figures/main"
TABLE_DIR = PAPER1 / "outputs/tables/main"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading station-pixel pairs ...")
pairs = pd.read_csv(STATION_PAIRS, parse_dates=["date"])
pairs["month"] = pairs["date"].dt.month
pairs = pairs[pairs["quality_flag"] == "valid"]

# Compute monthly Pearson r by region
def monthly_r(df, region):
    sub = df[df["project_region"] == region]
    r_vals = {}
    for m in range(1, 13):
        s = sub[sub["month"] == m]
        o = s["ideam_precip_mm"].values
        c = s["chirps_precip_mm"].values
        mask = np.isfinite(o) & np.isfinite(c)
        if mask.sum() >= 5:
            r_vals[m] = np.corrcoef(o[mask], c[mask])[0, 1]
        else:
            r_vals[m] = np.nan
    return pd.Series(r_vals, index=range(1, 13))

r_andes_st = monthly_r(pairs, "Andes")
r_orinoquia_st = monthly_r(pairs, "Orinoquia")

# ---------------------------------------------------------------------------
# Gridded reference
# ---------------------------------------------------------------------------
print("Loading gridded reference ...")
from shapely.geometry import shape, Point
import json, xarray as xr

ds_grid = xr.open_dataset(IDEAM_GRIDDED_NC)
ds_clim = xr.open_dataset(CHIRPS_CLIM)
ds_anom = xr.open_dataset(CHIRPS_ANOM)

with open(REGIONS_GEOJSON) as f:
    geo = json.load(f)
for feat in geo["features"]:
    nm = feat["properties"]["region"]
    poly = shape(feat["geometry"])
    if "Andes" in nm:
        andes_poly = poly
    elif "Orinoquia" in nm:
        orinoquia_poly = poly

# Build masks on CHIRPS grid
ch_lat = ds_clim.latitude.values
ch_lon = ds_clim.longitude.values
mask_a = np.zeros((len(ch_lat), len(ch_lon)), dtype=bool)
mask_o = np.zeros((len(ch_lat), len(ch_lon)), dtype=bool)
for i, la in enumerate(ch_lat):
    for j, lo in enumerate(ch_lon):
        pt = Point(lo, la)
        if andes_poly.contains(pt):
            mask_a[i, j] = True
        if orinoquia_poly.contains(pt):
            mask_o[i, j] = True

# Reconstruct CHIRPS monthly precip from anomalies
ch_mean = ds_clim["precip_mean"].values  # month x lat x lon
ch_std = ds_clim["precip_std"].values
ch_anom = ds_anom["precip_anomaly"].values  # time x lat x lon
ch_times = pd.to_datetime(ds_anom.time.values)

chirps_andes, chirps_orinoquia, dates = [], [], []
for t in range(len(ch_times)):
    dt = ch_times[t]
    if dt < pd.Timestamp("1981-01-01") or dt > pd.Timestamp("2023-12-31"):
        continue
    m = dt.month - 1
    precip = ch_anom[t] * ch_std[m] + ch_mean[m]
    chirps_andes.append(np.nanmean(precip[mask_a]))
    chirps_orinoquia.append(np.nanmean(precip[mask_o]))
    dates.append(dt)

# IDEAM gridded regional means
prcp = ds_grid["prcp"].values
g_lat = ds_grid.lat.values
g_lon = ds_grid.lon.values
g_times = pd.to_datetime(ds_grid.time.values)
mask_ga = np.zeros((len(g_lat), len(g_lon)), dtype=bool)
mask_go = np.zeros((len(g_lat), len(g_lon)), dtype=bool)
for i, la in enumerate(g_lat):
    for j, lo in enumerate(g_lon):
        pt = Point(lo, la)
        if andes_poly.contains(pt):
            mask_ga[i, j] = True
        if orinoquia_poly.contains(pt):
            mask_go[i, j] = True

ideam_andes = np.nanmean(prcp[:, mask_ga], axis=1)
ideam_orinoquia = np.nanmean(prcp[:, mask_go], axis=1)

# Align dates
date_map_a = {str(t.date()): v for t, v in zip(g_times, ideam_andes)}
date_map_o = {str(t.date()): v for t, v in zip(g_times, ideam_orinoquia)}
ca = [date_map_a.get(str(d.date()), np.nan) for d in dates]
co = [date_map_o.get(str(d.date()), np.nan) for d in dates]

# Monthly r for gridded
df_ga = pd.DataFrame({
    "month": pd.DatetimeIndex(dates).month,
    "chirps": chirps_andes, "ideam": ca,
}).dropna()
df_go = pd.DataFrame({
    "month": pd.DatetimeIndex(dates).month,
    "chirps": chirps_orinoquia, "ideam": co,
}).dropna()

def grid_monthly_r(df):
    r = {}
    for m in range(1, 13):
        s = df[df["month"] == m]
        o, c = s["ideam"].values, s["chirps"].values
        mask = np.isfinite(o) & np.isfinite(c)
        r[m] = np.corrcoef(o[mask], c[mask])[0, 1] if mask.sum() >= 5 else np.nan
    return pd.Series(r, index=range(1, 13))

r_andes_gr = grid_monthly_r(df_ga)
r_orinoquia_gr = grid_monthly_r(df_go)

ds_grid.close(); ds_clim.close(); ds_anom.close()

# ---------------------------------------------------------------------------
# Build matrix
# ---------------------------------------------------------------------------
row_labels = [
    "Andes — stations",
    "Orinoquia — stations",
    "Andes — IDEAM gridded",
    "Orinoquia — IDEAM gridded",
]
data = np.array([
    [r_andes_st.get(m, np.nan) for m in range(1, 13)],
    [r_orinoquia_st.get(m, np.nan) for m in range(1, 13)],
    [r_andes_gr.get(m, np.nan) for m in range(1, 13)],
    [r_orinoquia_gr.get(m, np.nan) for m in range(1, 13)],
])

# ---------------------------------------------------------------------------
# Figure — confusion-matrix style
# ---------------------------------------------------------------------------
print("Generating confusion-matrix-style heatmap ...")

fig, ax = plt.subplots(figsize=(13, 4.8))
fig.patch.set_facecolor("white")

vmin, vmax = np.nanmin(data), np.nanmax(data)
cmap = plt.cm.RdYlBu_r

im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)

# Cell annotations
for i in range(4):
    for j in range(12):
        val = data[i, j]
        if np.isfinite(val):
            # White text on dark cells, dark text on light cells
            color_pos = (val - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            text_color = "white" if abs(color_pos - 0.5) > 0.3 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color=text_color)

# Axes
ax.set_xticks(range(12))
ax.set_xticklabels(MONTH_NAMES, fontsize=10.5, fontweight="bold")
ax.set_yticks(range(4))
ax.set_yticklabels(row_labels, fontsize=10.5, fontweight="bold")
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")
ax.tick_params(top=False, left=False)

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, aspect=25)
cbar.set_label("Pearson r", fontsize=11, fontweight="bold", labelpad=8)
cbar.ax.tick_params(labelsize=9)

# Thin border around matrix
for i in range(4):
    for j in range(12):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                     fill=False, edgecolor="white", linewidth=2.5))

ax.set_xlim(-0.5, 11.5)
ax.set_ylim(-0.5, 3.5)

plt.tight_layout(pad=1.5)

# Save
png_path = FIG_DIR / "fig47_chirps_ideam_monthly_validation_matrix.png"
pdf_path = FIG_DIR / "fig47_chirps_ideam_monthly_validation_matrix.pdf"
fig.savefig(png_path, dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"  Saved: {png_path}")
print(f"  Saved: {pdf_path}")

# ---------------------------------------------------------------------------
# Also save monthly metrics table
# ---------------------------------------------------------------------------
def _kge(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if len(obs) < 3:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    a = np.std(sim) / np.std(obs) if np.std(obs) > 0 else np.nan
    b = np.mean(sim) / np.mean(obs) if np.mean(obs) != 0 else np.nan
    return 1.0 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)

rows = []
for src, region, df_reg in [
    ("IDEAM stations", "Andes", pairs[pairs["project_region"] == "Andes"]),
    ("IDEAM stations", "Orinoquia", pairs[pairs["project_region"] == "Orinoquia"]),
]:
    for m in range(1, 13):
        sub = df_reg[df_reg["month"] == m]
        o, s = sub["ideam_precip_mm"].values, sub["chirps_precip_mm"].values
        mask = np.isfinite(o) & np.isfinite(s)
        o, s = o[mask], s[mask]
        n = len(o)
        if n < 5:
            continue
        r = np.corrcoef(o, s)[0, 1]
        rmse = np.sqrt(np.mean((o - s) ** 2))
        mae = np.mean(np.abs(o - s))
        bias = np.mean(s - o)
        pbias = 100.0 * np.sum(s - o) / np.sum(o) if np.sum(o) != 0 else np.nan
        rows.append({
            "validation_source": src, "region": region,
            "month": m, "month_name": MONTH_NAMES[m - 1],
            "n_valid_pairs": n, "pearson_r": round(r, 4),
            "rmse_mm_month": round(rmse, 2), "mae_mm_month": round(mae, 2),
            "bias_mm_month": round(bias, 2), "pbias_percent": round(pbias, 2) if pd.notna(pbias) else None,
            "kge": round(_kge(o, s), 4),
        })

df_out = pd.DataFrame(rows)
csv_path = TABLE_DIR / "chirps_ideam_monthly_validation_metrics.csv"
df_out.to_csv(csv_path, index=False)
print(f"  Saved: {csv_path} ({len(df_out)} rows)")
print("Done.")

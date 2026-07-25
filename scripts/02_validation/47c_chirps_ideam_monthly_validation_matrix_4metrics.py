"""
47c_chirps_ideam_monthly_validation_matrix_4metrics.py
=======================================================
4-metric confusion-matrix-style heatmaps for CHIRPS vs IDEAM.
One panel per metric, each with its own colorbar.
"""

from __future__ import annotations

import os, sys, warnings, json
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from pathlib import Path
from shapely.geometry import shape, Point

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

OUT_DIR = PAPER1 / "outputs/figures/main"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHS = ["J","F","M","A","M","J","J","A","S","O","N","D"]
ROW_LABELS = [
    "Andes — stations",
    "Orinoquia — stations",
    "Andes — gridded",
    "Orinoquia — gridded",
]

# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------
print("Computing metrics ...")

# -- Station point-pixel --
pairs = pd.read_csv(STATION_PAIRS, parse_dates=["date"])
pairs["month"] = pairs["date"].dt.month
pairs = pairs[pairs["quality_flag"] == "valid"]

def compute_monthly(df, region):
    sub = df[df["project_region"] == region]
    out = {"pearson_r": {}, "rmse": {}, "mae": {}, "pbias": {}}
    for m in range(1, 13):
        s = sub[sub["month"] == m]
        o = s["ideam_precip_mm"].values
        c = s["chirps_precip_mm"].values
        mask = np.isfinite(o) & np.isfinite(c)
        o, c = o[mask], c[mask]
        if len(o) < 5:
            for k in out: out[k][m] = np.nan
            continue
        out["pearson_r"][m] = np.corrcoef(o, c)[0, 1]
        out["rmse"][m] = np.sqrt(np.mean((o - c) ** 2))
        out["mae"][m] = np.mean(np.abs(o - c))
        out["pbias"][m] = 100.0 * np.sum(c - o) / np.sum(o) if np.sum(o) != 0 else np.nan
    return out

st_andes = compute_monthly(pairs, "Andes")
st_orinoquia = compute_monthly(pairs, "Orinoquia")

# -- Gridded reference --
ds_grid = xr.open_dataset(IDEAM_GRIDDED_NC)
ds_clim = xr.open_dataset(CHIRPS_CLIM)
ds_anom = xr.open_dataset(CHIRPS_ANOM)

with open(REGIONS_GEOJSON) as f:
    geo = json.load(f)
for feat in geo["features"]:
    nm = feat["properties"]["region"]
    poly = shape(feat["geometry"])
    if "Andes" in nm: andes_poly = poly
    elif "Orinoquia" in nm: orinoquia_poly = poly

ch_lat = ds_clim.latitude.values; ch_lon = ds_clim.longitude.values
mask_a = np.zeros((len(ch_lat), len(ch_lon)), dtype=bool)
mask_o = np.zeros((len(ch_lat), len(ch_lon)), dtype=bool)
for i, la in enumerate(ch_lat):
    for j, lo in enumerate(ch_lon):
        pt = Point(lo, la)
        if andes_poly.contains(pt): mask_a[i, j] = True
        if orinoquia_poly.contains(pt): mask_o[i, j] = True

ch_mean = ds_clim["precip_mean"].values; ch_std = ds_clim["precip_std"].values
ch_anom = ds_anom["precip_anomaly"].values
ch_times = pd.to_datetime(ds_anom.time.values)
g_lat = ds_grid.lat.values; g_lon = ds_grid.lon.values
g_times = pd.to_datetime(ds_grid.time.values)
prcp = ds_grid["prcp"].values

mask_ga = np.zeros((len(g_lat), len(g_lon)), dtype=bool)
mask_go = np.zeros((len(g_lat), len(g_lon)), dtype=bool)
for i, la in enumerate(g_lat):
    for j, lo in enumerate(g_lon):
        pt = Point(lo, la)
        if andes_poly.contains(pt): mask_ga[i, j] = True
        if orinoquia_poly.contains(pt): mask_go[i, j] = True

ca, co, cd = [], [], []
for t in range(len(ch_times)):
    dt = ch_times[t]
    if dt < pd.Timestamp("1981-01-01") or dt > pd.Timestamp("2023-12-31"):
        continue
    m = dt.month - 1
    precip = ch_anom[t] * ch_std[m] + ch_mean[m]
    ca.append(np.nanmean(precip[mask_a]))
    co.append(np.nanmean(precip[mask_o]))
    cd.append(dt)

ideam_a = np.nanmean(prcp[:, mask_ga], axis=1)
ideam_o = np.nanmean(prcp[:, mask_go], axis=1)
dm_a = {str(t.date()): v for t, v in zip(g_times, ideam_a)}
dm_o = {str(t.date()): v for t, v in zip(g_times, ideam_o)}
ia = [dm_a.get(str(d.date()), np.nan) for d in cd]
io = [dm_o.get(str(d.date()), np.nan) for d in cd]
cm = pd.DatetimeIndex(cd).month

def grid_monthly(months, chirps, ideam):
    out = {"pearson_r": {}, "rmse": {}, "mae": {}, "pbias": {}}
    for m in range(1, 13):
        idx = np.where((months == m) & np.isfinite(chirps) & np.isfinite(ideam))[0]
        o, c = np.array(ideam)[idx], np.array(chirps)[idx]
        if len(o) < 5:
            for k in out: out[k][m] = np.nan
            continue
        out["pearson_r"][m] = np.corrcoef(o, c)[0, 1]
        out["rmse"][m] = np.sqrt(np.mean((o - c) ** 2))
        out["mae"][m] = np.mean(np.abs(o - c))
        out["pbias"][m] = 100.0 * np.sum(c - o) / np.sum(o) if np.sum(o) != 0 else np.nan
    return out

gr_andes = grid_monthly(cm, ca, ia)
gr_orinoquia = grid_monthly(cm, co, io)

ds_grid.close(); ds_clim.close(); ds_anom.close()

# ---------------------------------------------------------------------------
# Build 4D array: [metric, row, month]
# ---------------------------------------------------------------------------
METRICS = [
    ("pearson_r", "Pearson r", "higher", "{:.2f}"),
    ("rmse",       "RMSE (mm/mo)", "lower", "{:.0f}"),
    ("mae",        "MAE (mm/mo)", "lower", "{:.0f}"),
    ("pbias",      "PBIAS (%)", "lower", "{:.0f}"),
]

data_4d = np.zeros((4, 4, 12))
for mi, (key, _, _, _) in enumerate(METRICS):
    for ri, src in enumerate([st_andes, st_orinoquia, gr_andes, gr_orinoquia]):
        for m in range(1, 13):
            data_4d[mi, ri, m-1] = src[key].get(m, np.nan)

# ---------------------------------------------------------------------------
# Figure — 4 panels, confusion-matrix style
# ---------------------------------------------------------------------------
print("Generating 4-metric confusion-matrix figure ...")

fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
fig.patch.set_facecolor("white")

panel_labels = ["a", "b", "c", "d"]
cmap_r = plt.cm.RdYlBu_r   # higher better
cmap_l = plt.cm.RdYlBu      # lower better

for mi, (key, label, direction, fmt) in enumerate(METRICS):
    ax = axes[mi // 2, mi % 2]
    data = data_4d[mi]
    cmap = cmap_r if direction == "higher" else cmap_l

    vmin, vmax = np.nanmin(data), np.nanmax(data)
    if direction == "lower":
        vmin, vmax = vmax, vmin  # invert for color

    im = ax.imshow(data, cmap=cmap, aspect="auto",
                   vmin=np.nanmin(data), vmax=np.nanmax(data))

    # Cell values
    for i in range(4):
        for j in range(12):
            val = data[i, j]
            if np.isfinite(val):
                pos = (val - np.nanmin(data)) / (np.nanmax(data) - np.nanmin(data)) if np.nanmax(data) > np.nanmin(data) else 0.5
                txt_color = "white" if abs(pos - 0.5) > 0.3 else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        fontsize=9, fontweight="bold", color=txt_color)

    # Grid lines
    for i in range(4):
        for j in range(12):
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                         fill=False, edgecolor="white", linewidth=2))

    ax.set_xticks(range(12))
    ax.set_xticklabels(MONTHS, fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(4))
    ax.set_yticklabels(ROW_LABELS, fontsize=8, fontweight="bold")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(top=False, left=False)
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(-0.5, 3.5)

    # Panel label
    ax.text(0.015, 0.96, panel_labels[mi], transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

    # Colorbar per panel
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, aspect=30)
    cbar.set_label(label, fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=8)

plt.tight_layout(pad=2.5)

png_path = OUT_DIR / "fig47_chirps_ideam_monthly_validation_matrix_4metrics.png"
pdf_path = OUT_DIR / "fig47_chirps_ideam_monthly_validation_matrix_4metrics.pdf"
fig.savefig(png_path, dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"  Saved: {png_path}")
print(f"  Saved: {pdf_path}")
print("Done.")

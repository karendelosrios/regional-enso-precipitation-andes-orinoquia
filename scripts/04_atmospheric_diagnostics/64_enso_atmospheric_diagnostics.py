"""
64_enso_atmospheric_diagnostics.py
====================================
Genera 5 figuras de diagnostico atmosferico para responder al Revisor 2.
Sin dependencia de cartopy - usa matplotlib puro.

Figuras:
  X1: TCWV + viento 850hPa anomalia (El Nino - La Nina), 4 paneles estacionales
  X2: MFC 850hPa anomalia, 4 paneles estacionales
  X3: Omega 500hPa anomalia, 4 paneles estacionales
  X4: CAPE anomalia, 4 paneles estacionales
  X5: Correlacion ONI-precipitacion por banda de elevacion en Andes
"""
import sys, warnings, os
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW, FIGURES_DIR, REGIONS_DIR

warnings.filterwarnings("ignore")

OUTDIR = FIGURES_DIR / "atmospheric_diagnostics"
OUTDIR.mkdir(parents=True, exist_ok=True)

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}

# ============================================================
# CARGA DE DATOS
# ============================================================
print("Cargando datos...")
df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df["month"] = df["time"].dt.month
df["enso_phase"] = "Neutral"
df.loc[df["oni"] >= 0.5, "enso_phase"] = "El_Nino"
df.loc[df["oni"] <= -0.5, "enso_phase"] = "La_Nina"

import geopandas as gpd
andes_gdf = gpd.read_file(REGIONS_DIR / "region_andes.geojson")
orinoquia_gdf = gpd.read_file(REGIONS_DIR / "region_orinoquia.geojson")

era5_sfc = xr.open_dataset(DATA_RAW / "era5" / "era5_monthly_colombia.nc")
era5_plev = xr.open_dataset(DATA_RAW / "era5" / "era5_plev_colombia.nc")

cape_ds = None
cape_path = DATA_RAW / "era5" / "era5_cape_cin_colombia.nc"
if cape_path.exists():
    cape_ds = xr.open_dataset(cape_path)
    print("CAPE cargado")

tcwv_ds = None
tcwv_files = sorted((DATA_RAW / "era5").glob("era5_tcwv_*.nc"))
if tcwv_files:
    ds_list = []
    for fp in tcwv_files:
        ds = xr.open_dataset(fp)
        ds = ds.drop_vars(["expver", "number"], errors="ignore")
        ds_list.append(ds)
    tcwv_ds = xr.concat(ds_list, dim="valid_time")
    tcwv_ds = tcwv_ds.sortby("valid_time")
    tcwv_ds = tcwv_ds.rename({"valid_time": "time"})
    print(f"TCWV cargado: {dict(tcwv_ds.sizes)}")

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def get_seasonal_composite(da, df_ref, season_months, phase):
    phase_months = df_ref[(df_ref["month"].isin(season_months)) & (df_ref["enso_phase"] == phase)]
    if len(phase_months) == 0:
        return None
    times = phase_months["time"].values
    try:
        return da.sel(time=times, method="nearest").mean(dim="time")
    except:
        return None

def add_regions(ax, andes_gdf, orinoquia_gdf):
    """Draw Andes (solid) and Orinoquia (dashed) outlines."""
    for gdf, style in [(andes_gdf, 'k-'), (orinoquia_gdf, 'k--')]:
        for geom in gdf.geometry:
            polys = geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]
            for poly in polys:
                x, y = poly.exterior.xy
                ax.plot(x, y, style, linewidth=0.6)

def plot_map(ax, lon, lat, data, title, cmap="RdBu_r", vmin=-3, vmax=3):
    """Plot 2D field with region outlines."""
    im = ax.pcolormesh(lon, lat, data, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    ax.set_xlim(-82, -66)
    ax.set_ylim(-5, 14)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    add_regions(ax, andes_gdf, orinoquia_gdf)
    ax.grid(True, alpha=0.3)
    return im

# ============================================================
# FIGURA X1: TCWV + VIENTO 850hPa
# ============================================================
print("\nX1: TCWV + viento 850hPa...")
if tcwv_ds is not None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for i, (sn, sm) in enumerate(SEASONS.items()):
        ax = axes[i]
        el_nino = get_seasonal_composite(tcwv_ds["tcwv"], df, sm, "El_Nino")
        la_nina = get_seasonal_composite(tcwv_ds["tcwv"], df, sm, "La_Nina")
        if el_nino is not None and la_nina is not None:
            tcwv_a = (el_nino - la_nina).values
            vm = max(abs(np.nanpercentile(tcwv_a, 2)), abs(np.nanpercentile(tcwv_a, 98)), 4)
            im = plot_map(ax, tcwv_ds.longitude.values, tcwv_ds.latitude.values, tcwv_a,
                         sn, cmap="BrBG", vmin=-vm, vmax=vm)
            # Wind vectors
            u_el = get_seasonal_composite(era5_plev["u"].sel(pressure_level=850), df, sm, "El_Nino")
            u_la = get_seasonal_composite(era5_plev["u"].sel(pressure_level=850), df, sm, "La_Nina")
            v_el = get_seasonal_composite(era5_plev["v"].sel(pressure_level=850), df, sm, "El_Nino")
            v_la = get_seasonal_composite(era5_plev["v"].sel(pressure_level=850), df, sm, "La_Nina")
            if all(x is not None for x in [u_el, u_la, v_el, v_la]):
                s = 5; lats = era5_plev.latitude.values[::s]; lons = era5_plev.longitude.values[::s]
                ax.quiver(lons, lats, (u_el.values-u_la.values)[::s,::s],
                         (v_el.values-v_la.values)[::s,::s], scale=30, width=0.003, color="black", alpha=0.7)
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        ax.set_aspect("auto")
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    plt.colorbar(im, cax=cbar_ax, label="TCWV anomaly [kg/m2] (El Nino - La Nina)")
    fig.suptitle("X1: TCWV anomaly + 850hPa wind (El Nino - La Nina)", fontsize=12, fontweight="bold")
    fig.savefig(OUTDIR / "figX1_tcwv_wind850_enso_composite.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  X1: OK")

# ============================================================
# FIGURA X2: MFC 850hPa
# ============================================================
print("X2: MFC 850hPa...")
lat_p = era5_plev.latitude.values; lon_p = era5_plev.longitude.values
lat_r = np.deg2rad(lat_p); re = 6371000
dlon = np.deg2rad(np.abs(lon_p[1] - lon_p[0])); dlat = np.deg2rad(np.abs(lat_p[1] - lat_p[0]))

fig, axes = plt.subplots(2, 2, figsize=(14, 10)); axes = axes.flatten()
for i, (sn, sm) in enumerate(SEASONS.items()):
    ax = axes[i]
    el_t = df[(df["month"].isin(sm)) & (df["enso_phase"] == "El_Nino")]["time"].values
    la_t = df[(df["month"].isin(sm)) & (df["enso_phase"] == "La_Nina")]["time"].values
    if len(el_t) > 0 and len(la_t) > 0:
        for phase, times in [("el", el_t), ("la", la_t)]:
            q = era5_plev["q"].sel(pressure_level=850).sel(time=times, method="nearest").mean(dim="time").values
            u = era5_plev["u"].sel(pressure_level=850).sel(time=times, method="nearest").mean(dim="time").values
            v = era5_plev["v"].sel(pressure_level=850).sel(time=times, method="nearest").mean(dim="time").values
            qu, qv = q*u, q*v
            dqu_dx = np.gradient(qu, dlon, axis=1) / (re * np.cos(lat_r)[:, np.newaxis])
            dqv_dy = np.gradient(qv, dlat, axis=0) / re
            mfc = -(dqu_dx + dqv_dy)
            if phase == "el": mfc_el = mfc
            else: mfc_la = mfc
        mfc_a = (mfc_el - mfc_la) * 1e7
        vm = max(abs(np.nanpercentile(mfc_a, 2)), abs(np.nanpercentile(mfc_a, 98)), 0.1)
        im = plot_map(ax, lon_p, lat_p, mfc_a, sn, cmap="BrBG", vmin=-vm, vmax=vm)
    else:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
    ax.set_aspect("auto")
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
plt.colorbar(im, cax=cbar_ax, label="MFC 850hPa anomaly [x1e-7 kg/m2/s]")
fig.suptitle("X2: Moisture Flux Convergence 850hPa (El Nino - La Nina)", fontsize=12, fontweight="bold")
fig.savefig(OUTDIR / "figX2_mfc850_enso_composite.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("  X2: OK")

# ============================================================
# FIGURA X3: OMEGA 500hPa
# ============================================================
print("X3: Omega 500hPa...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10)); axes = axes.flatten()
for i, (sn, sm) in enumerate(SEASONS.items()):
    ax = axes[i]
    el_nino = get_seasonal_composite(era5_plev["w"].sel(pressure_level=500), df, sm, "El_Nino")
    la_nina = get_seasonal_composite(era5_plev["w"].sel(pressure_level=500), df, sm, "La_Nina")
    if el_nino is not None and la_nina is not None:
        omega_a = (el_nino - la_nina).values
        vm = max(abs(np.nanpercentile(omega_a, 2)), abs(np.nanpercentile(omega_a, 98)), 0.02)
        im = plot_map(ax, lon_p, lat_p, omega_a, sn, cmap="RdBu", vmin=-vm, vmax=vm)
    else:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
    ax.set_aspect("auto")
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
plt.colorbar(im, cax=cbar_ax, label="Omega 500hPa anomaly [Pa/s]\n(+) subsidence, (-) ascent")
fig.suptitle("X3: Vertical Velocity Omega 500hPa (El Nino - La Nina)", fontsize=12, fontweight="bold")
fig.savefig(OUTDIR / "figX3_omega500_enso_composite.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("  X3: OK")

# ============================================================
# FIGURA X4: CAPE
# ============================================================
print("X4: CAPE...")
if cape_ds is not None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10)); axes = axes.flatten()
    for i, (sn, sm) in enumerate(SEASONS.items()):
        ax = axes[i]
        el_nino = get_seasonal_composite(cape_ds["cape"], df, sm, "El_Nino")
        la_nina = get_seasonal_composite(cape_ds["cape"], df, sm, "La_Nina")
        if el_nino is not None and la_nina is not None:
            cape_a = (el_nino - la_nina).values
            vm = max(abs(np.nanpercentile(cape_a, 2)), abs(np.nanpercentile(cape_a, 98)), 50)
            im = plot_map(ax, cape_ds.longitude.values, cape_ds.latitude.values, cape_a,
                         sn, cmap="RdBu_r", vmin=-vm, vmax=vm)
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        ax.set_aspect("auto")
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    plt.colorbar(im, cax=cbar_ax, label="CAPE anomaly [J/kg] (El Nino - La Nina)\n(-) less unstable, (+) more unstable")
    fig.suptitle("X4: CAPE - Convective Available Potential Energy (El Nino - La Nina)", fontsize=12, fontweight="bold")
    fig.savefig(OUTDIR / "figX4_cape_enso_composite.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  X4: OK")
else:
    print("  X4: SKIP (no CAPE data)")

# ============================================================
# FIGURA X5: ELEVATION BANDS
# ============================================================
print("X5: Elevation bands...")
spatial_topo = pd.read_csv(DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv")
# Filter to Andes region only
spatial_topo = spatial_topo[spatial_topo["region"] == "Andes"].copy()
print(f"  Andes pixels: {len(spatial_topo)}")

elev_col = "elevation_m" if "elevation_m" in spatial_topo.columns else None

if elev_col is not None and "r_oni" in spatial_topo.columns:
    bands = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 6000)]
    labels = ["<1000 m", "1000-2000 m", "2000-3000 m", ">3000 m"]
    corrs, errs = [], []
    for lo, hi in bands:
        mask = (spatial_topo[elev_col] >= lo) & (spatial_topo[elev_col] < hi)
        vals = spatial_topo.loc[mask, "r_oni"].dropna().values
        if len(vals) > 5:
            corrs.append(np.mean(vals))
            errs.append(np.std(vals) / np.sqrt(len(vals)))
        else:
            corrs.append(np.nan); errs.append(np.nan)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(bands))
    ax.bar(x, corrs, 0.6, yerr=errs, color=["#5B9BD5","#ED7D31","#A5A5A5","#FFC000"], capsize=5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean ONI-precipitation correlation (r)")
    ax.set_xlabel("Elevation band")
    ax.set_title("X5: ONI-precipitation correlation by elevation band in Colombian Andes")
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(OUTDIR / "figX5_elevation_band_correlation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  X5: OK")
else:
    print("  X5: SKIP (no elevation data in spatial topography)")

# ============================================================
# FINALIZAR
# ============================================================
era5_sfc.close(); era5_plev.close()
if cape_ds is not None: cape_ds.close()

print(f"\n=== FIGURAS GENERADAS ===")
for f in sorted(OUTDIR.glob("*.png")):
    print(f"  {f.name} ({f.stat().st_size/1024:.0f} KB)")
print(f"\nDirectorio: {OUTDIR}")
print("PROCESO COMPLETADO")

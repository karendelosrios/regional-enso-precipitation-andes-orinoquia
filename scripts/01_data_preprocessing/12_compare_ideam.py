import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW, FIGURES_DIR, IDEAM_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

IDEAM_FILE = IDEAM_DIR / "prcp_mes_acum_1981_2023.nc"
CHIRPS_CLIM = DATA_PROCESSED / "chirps_climatology.nc"
CHIRPS_ANOM = DATA_PROCESSED / "chirps_anomaly_colombia.nc"

print("=" * 60)
print("COMPARACION CHIRPS vs IDEAM GRIDDED")
print("=" * 60)

print("\nCargando datos...")
ideam_ds = xr.open_dataset(IDEAM_FILE)
chirps_clim = xr.open_dataset(CHIRPS_CLIM)
chirps_anom = xr.open_dataset(CHIRPS_ANOM)

ideam = ideam_ds["prcp"]
ideam = ideam.sortby("time")
ideam = ideam.sel(time=slice("1981-01-01", "2023-12-01"))
print(f"  IDEAM: {ideam.shape}, time={ideam.time.values[0]} to {ideam.time.values[-1]}")

common_time = ideam.time.values
print(f"  Periodo comun: {common_time[0]} to {common_time[-1]} ({len(common_time)} meses)")

print("\nReconstruyendo CHIRPS mensual (climatologia + anomalia estandarizada)...")
chirps_clim_aligned = chirps_clim["precip_mean"].sel(
    month=chirps_anom["month"].sel(time=common_time)
)
chirps_std_aligned = chirps_clim["precip_std"].sel(
    month=chirps_anom["month"].sel(time=common_time)
)
chirps_anom_aligned = chirps_anom["precip_anomaly"].sel(time=common_time)
chirps_raw = chirps_anom_aligned * chirps_std_aligned + chirps_clim_aligned
print(f"  CHIRPS raw (reconstructed): {chirps_raw.shape}")

print("\nRegridding CHIRPS a la grilla IDEAM (0.1)...")
lat_ideam = ideam.lat.values
lon_ideam = ideam.lon.values
chirps_regrid = chirps_raw.interp(
    latitude=lat_ideam, longitude=lon_ideam, method="linear"
)
chirps_regrid = chirps_regrid.rename({"latitude": "lat", "longitude": "lon"})
print(f"  CHIRPS regridded: {chirps_regrid.shape}")

print("\nCalculando metricas pixel-wise...")
nt, nlat, nlon = ideam.shape

corr_map = np.full((nlat, nlon), np.nan)
rmse_map = np.full((nlat, nlon), np.nan)
bias_map = np.full((nlat, nlon), np.nan)

ideam_vals = ideam.values
chirps_vals = chirps_regrid.values

for i in range(nlat):
    for j in range(nlon):
        pi = ideam_vals[:, i, j]
        pc = chirps_vals[:, i, j]
        valid = ~np.isnan(pi) & ~np.isnan(pc) & (pi >= 0) & (pc >= 0)
        if valid.sum() > 50:
            corr_map[i, j] = np.corrcoef(pi[valid], pc[valid])[0, 1]
            rmse_map[i, j] = np.sqrt(np.mean((pi[valid] - pc[valid]) ** 2))
            bias_map[i, j] = np.mean(pi[valid] - pc[valid])

corr_global = np.nanmean(corr_map)
rmse_global = np.nanmean(rmse_map)
bias_global = np.nanmean(bias_map)
print(f"\nMetricas globales (promedio espacial):")
print(f"  Correlacion Pearson: {corr_global:.3f}")
print(f"  RMSE: {rmse_global:.1f} mm/mes")
print(f"  Bias (IDEAM - CHIRPS): {bias_global:.1f} mm/mes")

fig_dir = FIGURES_DIR / "validation"
fig_dir.mkdir(parents=True, exist_ok=True)
tab_dir = DATA_PROCESSED.parent.parent / "outputs" / "tables" / "advanced"
tab_dir.mkdir(parents=True, exist_ok=True)

summary = pd.DataFrame([
    {
        "comparison_source": "IDEAM gridded reference",
        "period_start": pd.Timestamp(common_time[0]).strftime("%Y-%m-%d"),
        "period_end": pd.Timestamp(common_time[-1]).strftime("%Y-%m-%d"),
        "n_months": len(common_time),
        "valid_pixels_corr": int(np.isfinite(corr_map).sum()),
        "mean_pixel_pearson_r": corr_global,
        "mean_pixel_rmse_mm_month": rmse_global,
        "mean_pixel_bias_ideam_minus_chirps_mm_month": bias_global,
        "chirps_reconstruction": "precip_anomaly * precip_std + precip_mean",
        "independence_note": "Comparison/evaluation only; strict independence from CHIRPS calibration sources is not assumed.",
    }
])
summary_path = tab_dir / "chirps_ideam_gridded_comparison_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"  Resumen guardado: {summary_path}")

lon2d, lat2d = np.meshgrid(lon_ideam, lat_ideam)

print("\n1. MAPA DE CORRELACION ESPACIAL")
fig, ax = plt.subplots(figsize=(10, 10))
im = ax.contourf(lon2d, lat2d, corr_map, levels=20, cmap="RdYlBu_r",
                 vmin=-0.5, vmax=1.0, extend="both")
plt.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
ax.set_title("Correlacion CHIRPS vs referencia IDEAM gridded (1981-2023)")
out = fig_dir / "correlation_map.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
print(f"  Guardado: {out}")

print("\n2. MAPA DE RMSE")
fig, ax = plt.subplots(figsize=(10, 10))
im = ax.contourf(lon2d, lat2d, rmse_map, levels=20, cmap="YlOrRd",
                 extend="max")
plt.colorbar(im, ax=ax, shrink=0.7, label="RMSE (mm/mes)")
ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
ax.set_title("RMSE CHIRPS vs referencia IDEAM gridded (1981-2023)")
out = fig_dir / "rmse_map.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
print(f"  Guardado: {out}")

print("\n3. MAPA DE SESGO (BIAS)")
fig, ax = plt.subplots(figsize=(10, 10))
vmax_bias = max(abs(np.nanpercentile(bias_map, 5)), abs(np.nanpercentile(bias_map, 95)))
im = ax.contourf(lon2d, lat2d, bias_map, levels=20, cmap="RdBu_r",
                 vmin=-vmax_bias, vmax=vmax_bias, extend="both")
plt.colorbar(im, ax=ax, shrink=0.7, label="Bias IDEAM - CHIRPS (mm/mes)")
ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
ax.set_title("Sesgo CHIRPS vs referencia IDEAM gridded (1981-2023)")
out = fig_dir / "bias_map.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
print(f"  Guardado: {out}")

print("\n4. SERIES DE TIEMPO PROMEDIO DOMINIO")
ideam_ts = np.nanmean(ideam_vals.reshape(nt, -1), axis=1)
chirps_ts = np.nanmean(chirps_vals.reshape(nt, -1), axis=1)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(common_time, ideam_ts, "b-", label="IDEAM", alpha=0.7, linewidth=0.8)
ax.plot(common_time, chirps_ts, "r-", label="CHIRPS", alpha=0.7, linewidth=0.8)
ax.set_xlabel("Tiempo"); ax.set_ylabel("Precipitacion media (mm/mes)")
ax.set_title("Comparacion de series CHIRPS vs referencia IDEAM gridded (promedio Colombia)")
ax.legend()
ax.grid(True, alpha=0.3)
out = fig_dir / "timeseries_comparison.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
print(f"  Guardado: {out}")

print("\n5. SCATTER PLOT")
valid = ~np.isnan(ideam_ts) & ~np.isnan(chirps_ts)
r_ts = np.corrcoef(ideam_ts[valid], chirps_ts[valid])[0, 1]
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(chirps_ts[valid], ideam_ts[valid], s=5, alpha=0.3, c="steelblue")
ax.plot([0, 400], [0, 400], "k--", linewidth=0.8, label="1:1")
lims = [0, max(ideam_ts[valid].max(), chirps_ts[valid].max())]
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("CHIRPS (mm/mes)"); ax.set_ylabel("IDEAM (mm/mes)")
ax.set_title(f"CHIRPS vs referencia IDEAM gridded (r = {r_ts:.3f})")
ax.legend(); ax.grid(True, alpha=0.3)
out = fig_dir / "scatter_comparison.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
print(f"  Guardado: {out}")

print(f"\nMetricas de serie temporal (promedio espacial):")
print(f"  Correlacion: {r_ts:.3f}")
print(f"  RMSE: {np.sqrt(np.nanmean((ideam_ts - chirps_ts)**2)):.1f} mm/mes")
print(f"  Bias: {np.nanmean(ideam_ts - chirps_ts):.1f} mm/mes")

print(f"\nTodos los resultados guardados en: {fig_dir}")
print("VALIDACION COMPLETADA")

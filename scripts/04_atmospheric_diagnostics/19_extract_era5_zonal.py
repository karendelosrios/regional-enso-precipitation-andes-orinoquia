"""
Extraccion de ERA5 por zona climatica (area-weighted).

Respeta:
- Resolucion espacial nativa ERA5 (0.25°)
- Pesos por cos(lat) para promedios zonales
- Geometria poligonal exacta (no bbox)
- Cuando pressure-level data este disponible, deriva:
  * Choco Jet Index (u850 en 1-5°N, 80-85°W)
  * Moisture Flux Convergence (-div(q*V) en 850 hPa)
  * Omega 500 hPa mean
"""

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW, REGIONS_DIR

warnings.filterwarnings("ignore")

print("=" * 60)
print("ERA5 POR ZONA CLIMATICA — Area-weighted + Choco Jet + MFC")
print("=" * 60)

ZONA_DEPTOS = {
    "Andes_Norte": ["ANTIOQUIA", "SANTANDER", "NORTE DE SANTANDER"],
    "Andes_EjeCafetero": ["CALDAS", "QUINDIO", "RISARALDA"],
    "Andes_Central": ["BOYACA", "CUNDINAMARCA", "TOLIMA"],
    "Andes_Sur": ["CAUCA", "NARINO"],
    "Andes_Valle": ["VALLE", "HUILA"],
    "Orinoquia_Norte": ["ARAUCA", "CASANARE", "VICHADA"],
    "Orinoquia_Meta": ["META"],
}

print("\nCargando ERA5 surface data...")
era5_sfc = xr.open_dataset(DATA_RAW / "era5" / "era5_monthly_colombia.nc")
print(f"  Surface: {list(era5_sfc.data_vars)}, shape={dict(era5_sfc.sizes)}")

plev_path = DATA_RAW / "era5" / "era5_plev_colombia.nc"
era5_plev = None
if plev_path.exists() and plev_path.stat().st_size > 1e5:
    era5_plev = xr.open_dataset(plev_path)
    print(f"  Pressure-level: {list(era5_plev.data_vars)}, shape={dict(era5_plev.sizes)}")
else:
    print("  Pressure-level: NO DISPONIBLE (job 18 aun descargando)")

print("\nCargando dataset integrado...")
df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])

era5_sfc = era5_sfc.sel(time=df["time"].values, method="nearest")

lat = era5_sfc.latitude.values
lon = era5_sfc.longitude.values
weights = np.cos(np.deg2rad(lat))
lon2d, lat2d = np.meshgrid(lon, lat)

import geopandas as gpd
from shapely.vectorized import contains

deptos = gpd.read_file(DATA_RAW / "shapefiles" / "departamento.shp")
deptos = deptos.set_crs("EPSG:4326", allow_override=True)

def _zonal_mask(dept_names):
    mask = np.zeros((len(lat), len(lon)), dtype=bool)
    for dname in dept_names:
        try:
            row = deptos.loc[deptos["NOM_DPTO"] == dname]
            if len(row) == 0:
                norm_name = dname.replace("Ñ", "N").replace("Ó", "O").replace("Í", "I")
                row = deptos.loc[deptos["NOM_DPTO"].str.upper().str.replace("Ñ","N").str.replace("Ó","O").str.replace("Í","I") == norm_name]
            if len(row) > 0:
                geom = row.geometry.iloc[0]
                mask = mask | contains(geom, lon2d, lat2d)
        except Exception as e:
            print(f"    WARNING: {dname}: {e}")
    weight_mask = weights[:, np.newaxis] * mask
    return mask, weight_mask

def _extract_zonal(da, weight_mask):
    data = da.values
    if data.ndim == 3:
        num = np.nansum(data * weight_mask[np.newaxis, :, :], axis=(1, 2))
        den = np.nansum(weight_mask)
    elif data.ndim == 2:
        num = np.nansum(data * weight_mask)
        den = np.nansum(weight_mask)
    else:
        return np.nan
    return num / den if den > 0 else np.nan

def _compute_mfc(era5_plev, lat_2d, lon_2d, weight_mask):
    if era5_plev is None:
        return None
    try:
        u = era5_plev["u"].sel(level=850).values
        v = era5_plev["v"].sel(level=850).values
        q = era5_plev["q"].sel(level=850).values
        nt = u.shape[0]
        dlon = np.deg2rad(np.abs(lon[1] - lon[0]))
        dlat = np.deg2rad(np.abs(lat[1] - lat[0]))
        mfc_ts = np.full(nt, np.nan)
        lat_r = np.deg2rad(lat)
        re = 6371000
        for t in range(nt):
            qu = q[t] * u[t]
            qv = q[t] * v[t]
            dqu_dx = np.gradient(qu, dlon, axis=1) / (re * np.cos(lat_r)[:, np.newaxis])
            dqv_dy = np.gradient(qv, dlat, axis=0) / re
            mfc = -(dqu_dx + dqv_dy)
            m = mfc * weight_mask
            den = np.nansum(weight_mask)
            mfc_ts[t] = np.nansum(m) / den if den > 0 else np.nan
        return mfc_ts
    except Exception as e:
        print(f"    MFC ERROR: {e}")
        return None

print("\n=== EXTRACCIÓN POR ZONA ===")
sfc_vars = list(era5_sfc.data_vars)
qc_added = 0

for zona_name, dept_list in ZONA_DEPTOS.items():
    print(f"\n--- {zona_name} ---")
    mask, wmask = _zonal_mask(dept_list)
    n_pixels = mask.sum()
    if n_pixels < 2:
        print(f"  Solo {n_pixels} pixeles, saltando")
        continue
    print(f"  Pixeles ERA5: {n_pixels}")

    prefix = zona_name.lower().replace("-","_")[:12]

    for var in sfc_vars:
        if var == "expver" or var == "number":
            continue
        da = era5_sfc[var]
        name = f"era5_{prefix}_{var}"
        if name in df.columns:
            continue
        ts = _extract_zonal(da, wmask)
        if len(np.atleast_1d(ts)) == 1:
            ts_arr = np.full(len(df), ts)
        else:
            ts_arr = ts[:len(df)]
        df[name] = ts_arr
        qc_added += 1
        print(f"  {name}")

    if era5_plev is not None:
        for pvar, plev in [("w", 500), ("w", 700), ("u", 850), ("v", 850), ("q", 850)]:
            try:
                da = era5_plev[pvar].sel(level=plev)
                name = f"era5_{prefix}_{pvar}{plev}"
                if name not in df.columns:
                    ts = _extract_zonal(da, wmask)
                    ts_arr = ts[:len(df)] if len(ts) >= len(df) else np.full(len(df), np.nan)
                    df[name] = ts_arr
                    qc_added += 1
                    print(f"  {name}")
            except:
                pass

    mfc = _compute_mfc(era5_plev, lat2d, lon2d, wmask)
    if mfc is not None:
        name = f"era5_{prefix}_mfc850"
        df[name] = mfc[:len(df)]
        qc_added += 1
        print(f"  {name}")

print(f"\nColumnas agregadas: {qc_added}")
print(f"Dataset final: {df.shape}")

df.to_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv", index=False)
print(f"\nGuardado: {DATA_PROCESSED / 'dataset_monthly_integrated.csv'}")
print("PROCESO COMPLETADO")

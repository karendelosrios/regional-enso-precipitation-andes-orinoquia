import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW, DATA_PROCESSED

warnings.filterwarnings("ignore")

print("=" * 60)
print("INTEGRANDO ERA5 AL DATASET COMBINADO")
print("=" * 60)

ERA5_FILE = DATA_RAW / "era5" / "era5_monthly_colombia.nc"
REGIONS_DIR = DATA_RAW / "regions"
REGIONS = {
    "Andes": REGIONS_DIR / "region_andes.geojson",
    "Orinoquia": REGIONS_DIR / "region_orinoquia.geojson",
}

print("\nCargando ERA5...")
ds = xr.open_dataset(ERA5_FILE)
print(f"  Dimensiones: {dict(ds.sizes)}")
print(f"  Variables: {list(ds.data_vars)}")

era5_records = []

for region_name, region_path in REGIONS.items():
    print(f"\nProcesando {region_name}...")
    gdf = gpd.read_file(region_path)
    poly = gdf.geometry.values[0]

    from shapely.geometry import Point

    lon_grid, lat_grid = np.meshgrid(ds.longitude.values, ds.latitude.values)
    points = np.array([Point(lon, lat) for lon, lat in zip(lon_grid.ravel(), lat_grid.ravel())])

    from shapely import contains
    mask_2d = contains(poly, points).reshape(lon_grid.shape)
    mask_da = xr.DataArray(
        mask_2d,
        dims=("latitude", "longitude"),
        coords={"latitude": ds.latitude.values, "longitude": ds.longitude.values},
        name=f"mask_{region_name.lower()}",
    )

    ds_sub = ds.where(mask_da, drop=True)

    lat_2d = np.deg2rad(ds_sub.latitude.values)
    w = np.cos(lat_2d)
    w_2d = w[:, np.newaxis] / w.sum()
    w_3d = w_2d[np.newaxis, :, :]

    for var_name in ds_sub.data_vars:
        data = ds_sub[var_name].values
        valid = ~np.isnan(data)
        w_valid = w_3d * valid
        w_valid = w_valid / w_valid.sum(axis=(1, 2), keepdims=True)
        weighted = np.nansum(data * w_valid, axis=(1, 2))

        col_name = f"{var_name}_{region_name.lower()}"
        for t_idx, t_val in enumerate(ds_sub.time.values):
            era5_records.append(
                {
                    "time": pd.Timestamp(t_val),
                    "variable": col_name,
                    "value": weighted[t_idx],
                }
            )

    print(f"  Celdas ERA5 en region: {int(mask_2d.sum())}")

df_era5_long = pd.DataFrame(era5_records)
print(f"\nERA5 en formato largo: {df_era5_long.shape}")

df_era5_wide = df_era5_long.pivot_table(
    index="time", columns="variable", values="value"
).reset_index()
df_era5_wide.columns.name = None

print(f"ERA5 en formato ancho: {df_era5_wide.shape}")
print(f"Columnas: {list(df_era5_wide.columns)}")

specific_humidity = {}
region_keys = {"andes": "Andes", "orinoquia": "Orinoquia"}

for reg_key, reg_cap in region_keys.items():
    t2m = df_era5_wide[f"t2m_{reg_key}"].values
    d2m = df_era5_wide[f"d2m_{reg_key}"].values
    sp = df_era5_wide[f"sp_{reg_key}"].values

    t2m_c = t2m - 273.15
    d2m_c = d2m - 273.15

    es_t = 6.112 * np.exp((17.67 * t2m_c) / (t2m_c + 243.5))
    es_d = 6.112 * np.exp((17.67 * d2m_c) / (d2m_c + 243.5))

    rh = (es_d / es_t).clip(0, 1)

    e_actual = rh * es_t
    q = 0.622 * e_actual / (sp / 100 - 0.378 * e_actual)

    col_name = f"q_{reg_key}_kgkg"
    df_era5_wide[col_name] = q
    print(f"  Humedad especifica {reg_cap}: media={np.mean(q)*1000:.2f} g/kg")

print("\nCargando dataset integrado existente...")
df_main = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df_main["time"] = pd.to_datetime(df_main["time"])

print(f"Dataset principal: {df_main.shape}")
print(f"Dataset ERA5: {df_era5_wide.shape}")

print("\nUniendo datasets...")
df_merged = df_main.merge(df_era5_wide, on="time", how="left")

print(f"Dataset combinado: {df_merged.shape[0]} filas x {df_merged.shape[1]} columnas")
print(f"Columnas nuevas ERA5: {[c for c in df_era5_wide.columns if c != 'time']}")

nulls = df_merged.isnull().sum()
if nulls.sum() > 0:
    print(f"\nValores nulos por columna:")
    print(nulls[nulls > 0])

out = DATA_PROCESSED / "dataset_monthly_integrated.csv"
df_merged.to_csv(out, index=False)
print(f"\nDataset guardado: {out}")
print("Proceso completado.")

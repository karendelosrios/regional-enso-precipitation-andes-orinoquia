import xarray as xr
import geopandas as gpd
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import rioxarray
import warnings

warnings.filterwarnings("ignore", category=xr.SerializationWarning)

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW, DATA_PROCESSED, CHIRPS_DIR

REGIONS_DIR = DATA_RAW / "regions"
CLIM_START, CLIM_END = 1981, 2010
LAT_BOUNDS = (-5, 16)
LON_BOUNDS = (-82, -66)

REGION_FILES = {
    "Andes": REGIONS_DIR / "region_andes.geojson",
    "Orinoquia": REGIONS_DIR / "region_orinoquia.geojson",
}

print("=" * 60)
print("PASO 1: Cargando archivos CHIRPS (1981-2026)")
print("=" * 60)

yearly_files = sorted(CHIRPS_DIR.glob("chirps-v2.0.*.monthly.nc"))
print(f"Archivos encontrados: {len(yearly_files)}")

def preprocess(ds):
    return ds.sel(latitude=slice(*LAT_BOUNDS), longitude=slice(*LON_BOUNDS))

ds_list = []
for fp in yearly_files:
    ds = xr.open_dataset(fp)
    ds = preprocess(ds)
    ds_list.append(ds)

ds = xr.concat(ds_list, dim="time")
ds = ds.sortby("time")
ds = ds.load()
print(f"Dataset shape: {ds.dims}")
print(f"Periodo: {ds.time.values[0]} a {ds.time.values[-1]}")
print(f"Memoria estimada: {ds.precip.values.nbytes / 1e6:.0f} MB")

print("\n" + "=" * 60)
print("PASO 2: Climatologia mensual 1981-2010")
print("=" * 60)

clim_mask = (ds.time.dt.year >= CLIM_START) & (ds.time.dt.year <= CLIM_END)
clim_period = ds.sel(time=clim_mask)
print(f"Meses en climatologia: {len(clim_period.time)}")

monthly_mean = clim_period.groupby("time.month").mean(dim="time", keep_attrs=True)["precip"]
monthly_std = clim_period.groupby("time.month").std(dim="time", keep_attrs=True)["precip"]

clim_ds = xr.Dataset({"precip_mean": monthly_mean, "precip_std": monthly_std})
clim_ds.attrs = {
    "title": "CHIRPS v2.0 monthly climatology Colombia",
    "period": f"{CLIM_START}-{CLIM_END}",
    "units": "mm/month",
    "description": "Monthly mean and std of precipitation",
}
clim_path = DATA_PROCESSED / "chirps_climatology.nc"
clim_ds.to_netcdf(clim_path)
print(f"Climatologia guardada: {clim_path}")

print("\n" + "=" * 60)
print("PASO 3: Anomalia estandarizada mensual")
print("=" * 60)

month = ds.time.dt.month
mean_aligned = monthly_mean.sel(month=month)
std_aligned = monthly_std.sel(month=month)

std_aligned = std_aligned.where(std_aligned > 0.1, other=1.0)
anomaly = (ds.precip - mean_aligned) / std_aligned
anomaly = anomaly.rename("precip_anomaly")
anomaly.attrs = {
    "long_name": "Standardized monthly precipitation anomaly",
    "units": "dimensionless",
    "climatology_period": f"{CLIM_START}-{CLIM_END}",
    "description": "(precip - monthly_mean) / monthly_std",
}

print(f"Anomalia shape: {anomaly.shape}")
print(f"Rango: {float(anomaly.min().values):.2f} a {float(anomaly.max().values):.2f}")

anom_path = DATA_PROCESSED / "chirps_anomaly_colombia.nc"
compressor = dict(zlib=True, complevel=4)
anomaly.to_netcdf(anom_path, encoding={"precip_anomaly": compressor})
print(f"Anomalias guardadas: {anom_path}")

print("\n" + "=" * 60)
print("PASO 4: Extraccion regional por poligonos")
print("=" * 60)

anomaly = anomaly.rio.write_crs("EPSG:4326")
time_vals = anomaly.time.values
regional_results = {}

for region_name, geojson_path in REGION_FILES.items():
    print(f"\nProcesando region: {region_name}")
    poly = gpd.read_file(geojson_path)
    poly = poly.to_crs("EPSG:4326")

    clipped = anomaly.rio.clip(poly.geometry, crs="EPSG:4326", drop=True)
    n_pixels = clipped.count().values
    print(f"  Pixeles en region: {n_pixels}")

    regional_mean = clipped.mean(dim=["latitude", "longitude"])
    regional_mean = regional_mean.load()
    regional_results[region_name] = regional_mean

    print(f"  Media regional: {float(regional_mean.mean().values):.3f}")

print("\n" + "=" * 60)
print("PASO 5: Guardando series regionales")
print("=" * 60)

regional_ds = xr.Dataset(regional_results)
regional_ds = regional_ds.assign_coords(time=time_vals)

reg_nc_path = DATA_PROCESSED / "regional_anomalies.nc"
regional_ds.to_netcdf(reg_nc_path, encoding={v: compressor for v in regional_ds.data_vars})
print(f"Regional NetCDF: {reg_nc_path}")

df = regional_ds.to_dataframe()
csv_path = DATA_PROCESSED / "regional_anomalies.csv"
df.to_csv(csv_path)
print(f"Regional CSV: {csv_path}")

print("\n" + "=" * 60)
print(f"Vista previa (primeras 5 filas):")
print("=" * 60)
print(df.head())

print("\n" + "*" * 60)
print("PROCESO COMPLETADO EXITOSAMENTE")
print("*" * 60)

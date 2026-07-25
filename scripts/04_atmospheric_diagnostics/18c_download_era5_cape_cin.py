"""
Descarga ERA5 single-level monthly means adicionales para Colombia.
Variables: CAPE, CIN, OLR.
Chunked por decadas para evitar timeouts del CDS API.
"""
import sys, time, warnings
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW

warnings.filterwarnings("ignore")

ERA5_DIR = DATA_RAW / "era5"
ERA5_DIR.mkdir(parents=True, exist_ok=True)

BBOX = [14, -82, -5, -66]

VARS = [
    "convective_available_potential_energy",
]

DECADES = [
    (1981, 1990), (1991, 2000), (2001, 2010),
    (2011, 2020), (2021, 2026),
]

print("=" * 60)
print("ERA5 SINGLE-LEVEL: CAPE + CIN + OLR --- COLOMBIA")
print(f"Variables: {VARS}")
print(f"Period: {DECADES[0][0]}-{DECADES[-1][1]}")
print("=" * 60)

import cdsapi

c = cdsapi.Client()

for start, end in DECADES:
    years = list(range(start, end + 1))
    out_file = ERA5_DIR / f"era5_cape_cin_{start}_{end}.nc"
    if out_file.exists() and out_file.stat().st_size > 1e5:
        print(f"\n{start}-{end}: ya existe ({out_file.stat().st_size/1e6:.0f} MB), saltando")
        continue

    print(f"\nDescargando {start}-{end}...")

    for attempt in range(3):
        try:
            result = c.retrieve(
                "reanalysis-era5-single-levels-monthly-means",
                {
                    "product_type": "monthly_averaged_reanalysis",
                    "variable": VARS,
                    "year": [str(y) for y in years],
                    "month": [f"{m:02d}" for m in range(1, 13)],
                    "time": "00:00",
                    "data_format": "netcdf",
                    "area": BBOX,
                },
            )
            result.download(out_file)
            size_mb = out_file.stat().st_size / 1e6
            print(f"  {start}-{end}: descargado ({size_mb:.0f} MB)")
            break
        except Exception as e:
            print(f"  Intento {attempt+1} fallo: {e}")
            if attempt < 2:
                print("  Reintentando en 30s...")
                time.sleep(30)
            else:
                print(f"  ABORTANDO {start}-{end}")

print("\n" + "=" * 60)
print("CONCATENANDO ARCHIVOS CAPE/CIN/OLR")
print("=" * 60)

nc_files = sorted(ERA5_DIR.glob("era5_cape_cin_*.nc"))
print(f"Archivos: {len(nc_files)}")

ds_list = []
for fp in nc_files:
    try:
        ds = xr.open_dataset(fp)
        ds = ds.drop_vars(["expver", "number"], errors="ignore")
        ds_list.append(ds)
    except Exception as e:
        print(f"  Error leyendo {fp.name}: {e}")

if ds_list:
    ds_full = xr.concat(ds_list, dim="valid_time")
    ds_full = ds_full.sortby("valid_time")
    ds_full = ds_full.rename({"valid_time": "time"})

    full_path = ERA5_DIR / "era5_cape_cin_colombia.nc"
    compressor = dict(zlib=True, complevel=4)
    encoding = {v: compressor for v in ds_full.data_vars}
    ds_full.to_netcdf(full_path, encoding=encoding)
    print(f"\nGuardado: {full_path}")
    print(f"  Dims: {dict(ds_full.sizes)}")
    print(f"  Vars: {list(ds_full.data_vars)}")

    print("\nLimpiando archivos decada...")
    for fp in nc_files:
        if fp.name == full_path.name:
            continue
        try:
            fp.unlink()
            print(f"  Eliminado: {fp.name}")
        except:
            pass
    print("\nPROCESO COMPLETADO")
else:
    print("No se pudo leer ningun archivo decadal.")

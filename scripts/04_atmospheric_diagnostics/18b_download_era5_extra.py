"""
Descarga ERA5 single-level monthly means ADICIONALES para Colombia.
Variables nuevas: total_column_water_vapour, outgoing_longwave_radiation.
Chunked por decadas.
"""
import sys, time, warnings
from pathlib import Path
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW

warnings.filterwarnings("ignore")

ERA5_DIR = DATA_RAW / "era5"
BBOX = [14, -82, -5, -66]

NEW_VARS = [
    "total_column_water_vapour",
    "outgoing_longwave_radiation",
]

DECADES = [(1981, 1990), (1991, 2000), (2001, 2010), (2011, 2020), (2021, 2026)]

print("=" * 60)
print("ERA5 SINGLE-LEVEL ADDITIONAL VARIABLES — COLOMBIA")
print(f"Variables: {NEW_VARS}")
print(f"Period: {DECADES[0][0]}-{DECADES[-1][1]}")
print("=" * 60)

import cdsapi
c = cdsapi.Client()

for start, end in DECADES:
    years = list(range(start, end + 1))
    out_file = ERA5_DIR / f"era5_extra_{start}_{end}.nc"
    if out_file.exists() and out_file.stat().st_size > 1e5:
        print(f"\n{start}-{end}: ya existe, saltando")
        continue
    print(f"\nDescargando {start}-{end}...")
    for attempt in range(3):
        try:
            result = c.retrieve(
                "reanalysis-era5-single-levels-monthly-means",
                {
                    "product_type": "monthly_averaged_reanalysis",
                    "variable": NEW_VARS,
                    "year": [str(y) for y in years],
                    "month": [f"{m:02d}" for m in range(1, 13)],
                    "time": "00:00",
                    "format": "netcdf",
                    "area": BBOX,
                },
            )
            result.download(out_file)
            print(f"  OK ({out_file.stat().st_size/1e6:.0f} MB)")
            break
        except Exception as e:
            print(f"  Intento {attempt+1} fallo: {e}")
            if attempt < 2:
                time.sleep(30)
            else:
                print(f"  ABORTANDO {start}-{end}")

print("\nConcatenando y agregando al archivo principal...")
nc_files = sorted(ERA5_DIR.glob("era5_extra_*.nc"))
ds_list = []
for fp in nc_files:
    try:
        ds = xr.open_dataset(fp)
        ds = ds.drop_vars(["expver", "number"], errors="ignore")
        ds_list.append(ds)
    except Exception as e:
        print(f"  Error: {fp.name}: {e}")

if ds_list:
    ds_extra = xr.concat(ds_list, dim="valid_time")
    ds_extra = ds_extra.sortby("valid_time")
    ds_extra = ds_extra.rename({"valid_time": "time"})

    main_path = ERA5_DIR / "era5_monthly_colombia.nc"
    ds_main = xr.open_dataset(main_path)
    for var in ds_extra.data_vars:
        da = ds_extra[var]
        if "expver" in da.dims:
            da = da.isel(expver=0)
        ds_main[var] = da
    compressor = dict(zlib=True, complevel=4)
    encoding = {v: compressor for v in ds_main.data_vars}
    ds_main.to_netcdf(main_path, encoding=encoding)
    print(f"  Actualizado: {main_path}")
    print(f"  Variables finales: {list(ds_main.data_vars)}")

    for fp in nc_files:
        try:
            fp.unlink()
            print(f"  Limpiado: {fp.name}")
        except:
            pass

print("\nPROCESO COMPLETADO")

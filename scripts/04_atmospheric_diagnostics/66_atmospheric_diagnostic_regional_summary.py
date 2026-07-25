"""Regional ENSO-phase summaries for the four atmospheric diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import ttest_ind
from shapely import contains_xy

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW, REGIONS_DIR, TABLES_DIR


SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}


def coord_names(da: xr.DataArray) -> tuple[str, str]:
    lat = "latitude" if "latitude" in da.coords else "lat"
    lon = "longitude" if "longitude" in da.coords else "lon"
    return lat, lon


def regional_monthly(da: xr.DataArray, geometry) -> pd.Series:
    lat_name, lon_name = coord_names(da)
    lat = da[lat_name].values
    lon = da[lon_name].values
    xx, yy = np.meshgrid(lon, lat)
    mask = contains_xy(geometry, xx, yy)
    weights = np.cos(np.deg2rad(lat))[:, None] * mask
    weights = xr.DataArray(weights, coords={lat_name: lat, lon_name: lon}, dims=(lat_name, lon_name))
    series = da.weighted(weights).mean((lat_name, lon_name)).to_series()
    series.index = pd.to_datetime(series.index)
    return series


def mfc850(ds: xr.Dataset) -> xr.DataArray:
    q = ds["q"].sel(pressure_level=850)
    u = ds["u"].sel(pressure_level=850)
    v = ds["v"].sel(pressure_level=850)
    lat = q.latitude.values
    lon = q.longitude.values
    re = 6.371e6
    dlat = np.deg2rad(float(np.abs(np.diff(lat).mean())))
    dlon = np.deg2rad(float(np.abs(np.diff(lon).mean())))
    qu = (q * u).values
    qv = (q * v).values
    dqu = np.gradient(qu, dlon, axis=2) / (re * np.cos(np.deg2rad(lat))[None, :, None])
    dqv = np.gradient(qv, dlat, axis=1) / re
    return xr.DataArray(
        -(dqu + dqv),
        coords=q.coords,
        dims=q.dims,
        name="mfc850",
        attrs={"units": "kg m-2 s-1"},
    )


def main() -> None:
    oni = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv", usecols=["time", "oni"])
    oni["time"] = pd.to_datetime(oni["time"])
    oni = oni.set_index("time")["oni"]

    plev = xr.open_dataset(DATA_RAW / "era5" / "era5_plev_colombia.nc")
    cape = xr.open_dataset(DATA_RAW / "era5" / "era5_cape_cin_colombia.nc")["cape"]
    tcwv_files = sorted((DATA_RAW / "era5").glob("era5_tcwv_*.nc"))
    tcwv_parts = [xr.open_dataset(path)["tcwv"].rename({"valid_time": "time"}) for path in tcwv_files]
    tcwv = xr.concat(tcwv_parts, dim="time", join="exact").sortby("time")

    variables = {
        "TCWV": (tcwv, "kg m-2"),
        "MFC850": (mfc850(plev) * 1e7, "1e-7 kg m-2 s-1"),
        "omega500": (plev["w"].sel(pressure_level=500), "Pa s-1"),
        "CAPE": (cape, "J kg-1"),
    }

    rows = []
    for region, path in {
        "Andes": REGIONS_DIR / "region_andes.geojson",
        "Orinoquia": REGIONS_DIR / "region_orinoquia.geojson",
    }.items():
        geom = gpd.read_file(path).geometry.union_all()
        for variable, (da, units) in variables.items():
            series = regional_monthly(da, geom)
            common = pd.concat([series.rename("value"), oni], axis=1).dropna()
            for season, months in SEASONS.items():
                sub = common[common.index.month.isin(months)]
                el = sub.loc[sub.oni >= 0.5, "value"].to_numpy()
                la = sub.loc[sub.oni <= -0.5, "value"].to_numpy()
                stat = ttest_ind(el, la, equal_var=False, nan_policy="omit")
                rows.append(
                    {
                        "region": region,
                        "variable": variable,
                        "season": season,
                        "period_start": common.index.min().strftime("%Y-%m"),
                        "period_end": common.index.max().strftime("%Y-%m"),
                        "n_el_nino": len(el),
                        "n_la_nina": len(la),
                        "el_nino_mean": np.mean(el),
                        "la_nina_mean": np.mean(la),
                        "difference_el_minus_la": np.mean(el) - np.mean(la),
                        "welch_p": stat.pvalue,
                        "units": units,
                    }
                )

    out = pd.DataFrame(rows)
    path = TABLES_DIR / "atmospheric_diagnostic_regional_summary.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()

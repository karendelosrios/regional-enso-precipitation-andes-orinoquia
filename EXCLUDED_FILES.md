# Excluded Files

The following file classes are intentionally excluded from the public repository.

| Pattern | Reason |
|---|---|
| `data/raw/chirps/*.nc` | large CHIRPS raw NetCDF files; obtain from Climate Hazards Group |
| `data/raw/era5/*.nc` | ERA5 raw NetCDF files; obtain from Copernicus Climate Data Store |
| `data/raw/IDEAM/**` | IDEAM provider-governed products are not redistributed |
| `data/raw/ideam_stations/**` | IDEAM station records are not redistributed |
| `data/processed/*.nc` | derived NetCDF files excluded to keep the package lightweight |
| `data/processed/chirps_ideam_station*_monthly.csv` | station-pixel derived files may encode restricted station information |
| `data/processed/ideam_station_monthly_precip.csv` | IDEAM station-derived precipitation product |
| `data/processed/chirps_anomaly_colombia.nc` | large gridded intermediate product |
| `data/processed/chirps_climatology.nc` | large gridded intermediate product |
| `data/processed/dem_mosaic.npy` | large binary terrain intermediate product |
| `*.env` | credential or local configuration file |
| `**/__pycache__/**` | Python cache |
| `tmp/**` | temporary rendering and build products |
| `manuscript/**/*.aux` | LaTeX build artifact |
| `manuscript/**/*.log` | LaTeX build artifact |
| `figures/**` | final manuscript figure products are not redistributed in the results-only package |
| `tables/**` | paper-facing table folders are replaced by analysis-oriented outputs |

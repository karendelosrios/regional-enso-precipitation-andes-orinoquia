# Data README

## Included

- `derived/`: selected lightweight derived CSV products used for aggregate reproducibility checks.
- `region_definitions/`: GeoJSON masks for the Andes, Orinoquia, and combined study domains.

## Not Included

The following inputs must be obtained from original providers according to their terms:

- CHIRPS v2.0 monthly precipitation from the Climate Hazards Group.
- ERA5 atmospheric fields from the Copernicus Climate Data Store.
- ONI and ENSO indices from NOAA climate-data portals.
- IDEAM station or gridded precipitation products from IDEAM and Colombian open-data channels.
- Natural Earth boundary data.
- Bureau of Meteorology of Australia MJO RMM data, where used.

Raw CHIRPS and ERA5 NetCDF files, restricted IDEAM station data, credentials, caches, and temporary build products are intentionally excluded from this repository.

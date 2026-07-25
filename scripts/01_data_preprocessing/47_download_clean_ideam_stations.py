"""
Script 47: Download, clean, and aggregate IDEAM station precipitation.

Purpose
-------
Create an auditable monthly station precipitation dataset for station-pixel
comparison with CHIRPS. CHIRPS remains the spatial base of the project.

Inputs downloaded/used
----------------------
- IDEAM daily precipitation ZIP:
  https://bart.ideam.gov.co/PQRS/AQTSUtils/PrecipitacionNacionalDiaria.zip
- Datos Abiertos Colombia station catalog:
  https://www.datos.gov.co/resource/hp9r-jxuu.csv

Outputs
-------
- data/raw/ideam_stations/PrecipitacionNacionalDiaria.zip
- data/raw/ideam_stations/ideam_station_catalog_hp9r-jxuu.csv
- data/raw/ideam_stations/source_metadata.md
- data/processed/ideam_station_monthly_precip.csv
- outputs/tables/advanced/ideam_station_inventory.csv
- outputs/tables/advanced/ideam_station_coverage_by_region.csv
- outputs/figures/advanced/fig36_ideam_station_map.png
- outputs/figures/advanced/fig36_ideam_station_coverage.png
"""

from __future__ import annotations

import calendar
import re
import sys
import urllib.request
import warnings
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW, FIGURES_DIR, REGIONS_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

RAW_DIR = DATA_RAW / "ideam_stations"
RAW_DIR.mkdir(parents=True, exist_ok=True)
TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV.mkdir(parents=True, exist_ok=True)
FIG_ADV.mkdir(parents=True, exist_ok=True)

ZIP_URL = "https://bart.ideam.gov.co/PQRS/AQTSUtils/PrecipitacionNacionalDiaria.zip"
CATALOG_URL = "https://www.datos.gov.co/resource/hp9r-jxuu.csv?$limit=50000"
ZIP_PATH = RAW_DIR / "PrecipitacionNacionalDiaria.zip"
CATALOG_PATH = RAW_DIR / "ideam_station_catalog_hp9r-jxuu.csv"
METADATA_PATH = RAW_DIR / "source_metadata.md"

MONTHLY_PATH = DATA_PROCESSED / "ideam_station_monthly_precip.csv"
INVENTORY_PATH = TAB_ADV / "ideam_station_inventory.csv"
COVERAGE_PATH = TAB_ADV / "ideam_station_coverage_by_region.csv"
MAP_PATH = FIG_ADV / "fig36_ideam_station_map.png"
COVERAGE_FIG_PATH = FIG_ADV / "fig36_ideam_station_coverage.png"

MIN_MONTH_COMPLETENESS = 0.80
DAILY_EXTREME_MM = 500.0
MONTHLY_EXTREME_MM = 2000.0


def download_if_missing(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        print(f"  Exists: {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"  Downloading: {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        path.write_bytes(response.read())
    print(f"  Saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")


def normalize_station_catalog(path: Path) -> pd.DataFrame:
    catalog = pd.read_csv(path, dtype=str)
    rename_map = {
        "codigo": "station_id",
        "nombre": "station_name",
        "latitud": "latitude",
        "longitud": "longitude",
        "altitud": "elevation_m",
    }
    catalog = catalog.rename(columns=rename_map)
    keep_cols = [
        "station_id", "station_name", "latitude", "longitude", "elevation_m",
        "categoria", "tecnologia", "estado", "departamento", "municipio",
        "fecha_instalacion", "fecha_suspension", "entidad",
    ]
    for col in keep_cols:
        if col not in catalog.columns:
            catalog[col] = np.nan
    catalog = catalog[keep_cols].drop_duplicates("station_id")
    catalog["station_id"] = catalog["station_id"].astype(str).str.strip()
    for col in ["latitude", "longitude", "elevation_m"]:
        catalog[col] = pd.to_numeric(catalog[col], errors="coerce")

    # Valid Colombian coordinate envelope.
    valid_coords = (
        catalog["latitude"].between(-5, 14.5)
        & catalog["longitude"].between(-83, -64)
    )
    catalog.loc[~valid_coords, ["latitude", "longitude"]] = np.nan
    return catalog


def assign_regions(catalog: pd.DataFrame) -> pd.DataFrame:
    regions = gpd.read_file(REGIONS_DIR / "regions_andes_orinoquia.geojson").to_crs("EPSG:4326")
    valid = catalog.dropna(subset=["latitude", "longitude"]).copy()
    points = gpd.GeoDataFrame(
        valid,
        geometry=gpd.points_from_xy(valid["longitude"], valid["latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, regions[["region", "geometry"]], how="left", predicate="within")
    joined["project_region"] = joined["region"].fillna("Outside")
    region_map = joined.set_index("station_id")["project_region"].to_dict()
    catalog["project_region"] = catalog["station_id"].map(region_map).fillna("Unknown")
    return catalog


def station_code_from_name(filename: str) -> str | None:
    match = re.search(r"@(\d+)\.data$", filename)
    return match.group(1) if match else None


def aggregate_station_file(zip_obj: ZipFile, info, metadata: dict) -> pd.DataFrame | None:
    station_id = station_code_from_name(info.filename)
    if station_id is None:
        return None

    raw = zip_obj.read(info.filename)
    if not raw.strip():
        return None

    df = pd.read_csv(BytesIO(raw), sep="|", dtype={"Valor": "float64"})
    if not {"Fecha", "Valor"}.issubset(df.columns):
        return None

    df = df.rename(columns={"Fecha": "date", "Valor": "daily_precip_mm"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["daily_precip_mm"] = pd.to_numeric(df["daily_precip_mm"], errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        return None

    # Daily quality controls. We do not impute missing data.
    df = df.drop_duplicates(subset=["date"])
    df["valid_daily"] = (
        df["daily_precip_mm"].notna()
        & (df["daily_precip_mm"] >= 0)
        & (df["daily_precip_mm"] <= DAILY_EXTREME_MM)
    )
    df["negative_daily"] = df["daily_precip_mm"] < 0
    df["extreme_daily"] = df["daily_precip_mm"] > DAILY_EXTREME_MM
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_start"] = df["date"].dt.to_period("M").dt.to_timestamp()

    grouped = df.groupby(["year", "month", "month_start"], as_index=False).agg(
        raw_days=("daily_precip_mm", "size"),
        valid_days=("valid_daily", "sum"),
        negative_days=("negative_daily", "sum"),
        extreme_days=("extreme_daily", "sum"),
        precip_sum_valid=("daily_precip_mm", lambda s: s[(s >= 0) & (s <= DAILY_EXTREME_MM)].sum()),
    )
    grouped["expected_days"] = grouped.apply(
        lambda r: calendar.monthrange(int(r["year"]), int(r["month"]))[1], axis=1
    )
    grouped["completeness"] = grouped["valid_days"] / grouped["expected_days"]
    grouped["precip_mm"] = grouped["precip_sum_valid"].where(
        grouped["completeness"] >= MIN_MONTH_COMPLETENESS, np.nan
    )

    flags = []
    for _, row in grouped.iterrows():
        row_flags = []
        if row["completeness"] < MIN_MONTH_COMPLETENESS:
            row_flags.append("incomplete_month")
        if row["negative_days"] > 0:
            row_flags.append("negative_daily_removed")
        if row["extreme_days"] > 0:
            row_flags.append("extreme_daily_removed")
        if pd.notna(row["precip_mm"]) and row["precip_mm"] > MONTHLY_EXTREME_MM:
            row_flags.append("suspicious_month_gt_2000mm")
        flags.append(";".join(row_flags) if row_flags else "valid")
    grouped["quality_flag"] = flags

    grouped["station_id"] = station_id
    for col, value in metadata.items():
        grouped[col] = value
    grouped["date"] = grouped["month_start"].dt.strftime("%Y-%m-%d")
    grouped["source"] = "IDEAM Precipitacion Nacional Diaria"

    cols = [
        "station_id", "station_name", "latitude", "longitude", "elevation_m",
        "project_region", "date", "year", "month", "precip_mm", "source",
        "quality_flag", "valid_days", "expected_days", "completeness",
        "raw_days", "negative_days", "extreme_days",
    ]
    return grouped[cols]


def create_inventory(monthly: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    grouped = monthly.groupby("station_id", as_index=False).agg(
        first_date=("date", "min"),
        last_date=("date", "max"),
        n_months_total=("date", "size"),
        n_months_valid=("precip_mm", lambda s: int(s.notna().sum())),
        mean_monthly_precip_mm=("precip_mm", "mean"),
        max_monthly_precip_mm=("precip_mm", "max"),
    )
    grouped["completeness_percent"] = 100 * grouped["n_months_valid"] / grouped["n_months_total"]
    meta_cols = [
        "station_id", "station_name", "latitude", "longitude", "elevation_m",
        "project_region",
    ]
    inventory = catalog[meta_cols].merge(grouped, on="station_id", how="inner")
    return inventory[
        [
            "station_id", "station_name", "latitude", "longitude", "elevation_m",
            "project_region", "first_date", "last_date", "n_months_total",
            "n_months_valid", "completeness_percent", "mean_monthly_precip_mm",
            "max_monthly_precip_mm",
        ]
    ].sort_values(["project_region", "station_id"])


def create_coverage_by_region(inventory: pd.DataFrame) -> pd.DataFrame:
    inv = inventory.copy()
    inv["first_date_dt"] = pd.to_datetime(inv["first_date"])
    inv["last_date_dt"] = pd.to_datetime(inv["last_date"])
    inv["covers_1981_2023"] = (inv["first_date_dt"] <= pd.Timestamp("1981-01-01")) & (
        inv["last_date_dt"] >= pd.Timestamp("2023-12-01")
    )
    return inv.groupby("project_region", as_index=False).agg(
        n_stations=("station_id", "nunique"),
        n_stations_1981_2023=("covers_1981_2023", "sum"),
        median_completeness_percent=("completeness_percent", "median"),
        first_date_min=("first_date", "min"),
        last_date_max=("last_date", "max"),
    )


def make_figures(inventory: pd.DataFrame, monthly: pd.DataFrame) -> None:
    regions = gpd.read_file(REGIONS_DIR / "regions_andes_orinoquia.geojson").to_crs("EPSG:4326")
    valid = inventory.dropna(subset=["latitude", "longitude"]).copy()
    points = gpd.GeoDataFrame(
        valid,
        geometry=gpd.points_from_xy(valid["longitude"], valid["latitude"]),
        crs="EPSG:4326",
    )

    colors = {"Andes": "#2E86AB", "Orinoquia": "#A23B72", "Outside": "#8A8A8A", "Unknown": "#CCCCCC"}
    fig, ax = plt.subplots(figsize=(8, 9))
    regions.boundary.plot(ax=ax, color="black", linewidth=1.0)
    for region, sub in points.groupby("project_region"):
        ax.scatter(
            sub["longitude"], sub["latitude"],
            s=np.clip(sub["completeness_percent"], 10, 80),
            c=colors.get(region, "#CCCCCC"),
            label=f"{region} (n={len(sub)})",
            alpha=0.65,
            edgecolor="none",
        )
    ax.set_title("IDEAM daily precipitation stations used for monthly validation")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(MAP_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Compact temporal coverage heatmap for stations inside project regions.
    in_regions = monthly[monthly["project_region"].isin(["Andes", "Orinoquia"])].copy()
    in_regions["year"] = pd.to_numeric(in_regions["year"], errors="coerce").astype("Int64")
    valid_counts = (
        in_regions[in_regions["precip_mm"].notna()]
        .groupby(["project_region", "station_id", "year"], as_index=False)
        .size()
    )
    if valid_counts.empty:
        return
    station_order = (
        inventory[inventory["project_region"].isin(["Andes", "Orinoquia"])]
        .sort_values(["project_region", "completeness_percent"], ascending=[True, False])
        ["station_id"]
        .tolist()
    )
    matrix = valid_counts.pivot_table(index="station_id", columns="year", values="size", fill_value=0)
    matrix = matrix.reindex([s for s in station_order if s in matrix.index])
    # Limit heatmap to most complete 250 stations for readability.
    matrix = matrix.iloc[:250]

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(matrix.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=12)
    ax.set_title("IDEAM station monthly coverage (valid months per year)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Stations (top 250 by regional completeness)")
    years = matrix.columns.to_numpy()
    tick_idx = np.linspace(0, len(years) - 1, min(10, len(years))).astype(int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(years[tick_idx], rotation=45)
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Valid months/year")
    fig.savefig(COVERAGE_FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_source_metadata(inventory: pd.DataFrame, coverage: pd.DataFrame) -> None:
    coverage_text = coverage.to_csv(index=False).strip()
    text = f"""# IDEAM station precipitation source metadata

Downloaded/processed: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Data sources

1. Daily precipitation time series by station
   - URL: {ZIP_URL}
   - Local file: `data/raw/ideam_stations/PrecipitacionNacionalDiaria.zip`
   - Provider: IDEAM, Colombia
   - Raw format: ZIP with one `.data` file per station code.
   - Raw columns: `Fecha|Valor`
   - Temporal resolution: daily, timestamped at 07:00 local file time.
   - Units: millimeters/day, inferred from IDEAM precipitation convention and file content.
   - Access/use notes: IDEAM public hydrometeorological download. IDEAM notes
     that some automatic-station information may be preliminary until technical
     validation is complete; retain source attribution and quality caveats.

2. Station metadata catalog
   - URL: {CATALOG_URL}
   - Local file: `data/raw/ideam_stations/ideam_station_catalog_hp9r-jxuu.csv`
   - Provider: Datos Abiertos Colombia / IDEAM
   - Key fields: station code, name, category, status, department, municipality,
     latitude, longitude, altitude, installation/suspension dates.
   - License/use notes: Datos Abiertos Colombia publishes public data for reuse
     under open licensing; its FAQ identifies Creative Commons
     Attribution-ShareAlike 4.0 International as the recommended open license.
     Verify the dataset page if a journal requires exact license wording.

## Processing rules

- Daily values < 0 are excluded and flagged.
- Daily values > {DAILY_EXTREME_MM:.0f} mm/day are excluded and flagged.
- Monthly totals are accepted only when valid daily completeness >= {MIN_MONTH_COMPLETENESS:.2f}.
- Months below this threshold are retained but `precip_mm` is set to missing and
  `quality_flag = incomplete_month`.
- Monthly totals > {MONTHLY_EXTREME_MM:.0f} mm/month are retained but flagged as suspicious.
- No missing precipitation values are interpolated.
- Stations are assigned to Andes/Orinoquia/Outside using
  `data/raw/regions/regions_andes_orinoquia.geojson`.

## Output summary

- Total stations with processed precipitation and metadata: {len(inventory)}
- Project-region coverage (CSV):

```csv
{coverage_text}
```

## Methodological note

These station time series are intended for station-pixel comparison with
CHIRPS. They do not replace CHIRPS as the spatial precipitation base and they
are separate from the existing IDEAM gridded merged station-satellite product.
They should not be described as a strict independent validation unless
independence from CHIRPS calibration sources is documented.
"""
    METADATA_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    print("=" * 70)
    print("SCRIPT 47: IDEAM STATION PRECIPITATION DOWNLOAD/CLEAN")
    print("=" * 70)

    print("\n1. Downloading official raw inputs if missing")
    download_if_missing(ZIP_URL, ZIP_PATH)
    download_if_missing(CATALOG_URL, CATALOG_PATH)

    print("\n2. Loading station catalog")
    catalog = normalize_station_catalog(CATALOG_PATH)
    catalog = assign_regions(catalog)
    meta_map = catalog.set_index("station_id").to_dict(orient="index")
    print(f"  Catalog stations: {len(catalog)}")

    print("\n3. Aggregating daily station files to monthly totals")
    if MONTHLY_PATH.exists():
        print(f"  Reusing existing monthly dataset: {MONTHLY_PATH}")
        monthly = pd.read_csv(MONTHLY_PATH)
    else:
        chunks = []
        skipped_no_metadata = 0
        skipped_empty = 0
        with ZipFile(ZIP_PATH) as z:
            infos = [info for info in z.infolist() if info.filename.endswith(".data")]
            print(f"  Station files in ZIP: {len(infos)}")
            for k, info in enumerate(infos, start=1):
                station_id = station_code_from_name(info.filename)
                if station_id not in meta_map:
                    skipped_no_metadata += 1
                    continue
                monthly_part = aggregate_station_file(z, info, meta_map[station_id])
                if monthly_part is None or monthly_part.empty:
                    skipped_empty += 1
                    continue
                chunks.append(monthly_part)
                if k % 500 == 0:
                    print(f"    processed {k}/{len(infos)} files")

        if not chunks:
            raise RuntimeError("No station monthly records were processed.")
        monthly = pd.concat(chunks, ignore_index=True)
        monthly["precip_mm"] = monthly["precip_mm"].where(monthly["precip_mm"].isna() | (monthly["precip_mm"] >= 0), np.nan)
        monthly.to_csv(MONTHLY_PATH, index=False)
        print(f"  Saved monthly dataset: {MONTHLY_PATH} ({len(monthly):,} rows)")
        print(f"  Skipped files without metadata: {skipped_no_metadata}")
        print(f"  Skipped empty/bad files: {skipped_empty}")

    print("\n4. Creating inventory and regional coverage tables")
    if INVENTORY_PATH.exists() and COVERAGE_PATH.exists():
        inventory = pd.read_csv(INVENTORY_PATH)
        coverage = pd.read_csv(COVERAGE_PATH)
        print(f"  Reusing: {INVENTORY_PATH} ({len(inventory)} stations)")
        print(f"  Reusing: {COVERAGE_PATH}")
    else:
        inventory = create_inventory(monthly, catalog)
        coverage = create_coverage_by_region(inventory)
        inventory.to_csv(INVENTORY_PATH, index=False)
        coverage.to_csv(COVERAGE_PATH, index=False)
        print(f"  Saved: {INVENTORY_PATH} ({len(inventory)} stations)")
        print(f"  Saved: {COVERAGE_PATH}")
    print(coverage.to_string(index=False))

    print("\n5. Creating exploratory figures")
    make_figures(inventory, monthly)
    print(f"  Saved: {MAP_PATH}")
    print(f"  Saved: {COVERAGE_FIG_PATH}")

    print("\n6. Writing source metadata")
    write_source_metadata(inventory, coverage)
    print(f"  Saved: {METADATA_PATH}")

    print("\nSUCCESS CRITERIA SUMMARY")
    total = len(inventory)
    n_andes = int((inventory["project_region"] == "Andes").sum())
    n_orino = int((inventory["project_region"] == "Orinoquia").sum())
    first_date = inventory["first_date"].min()
    last_date = inventory["last_date"].max()
    mean_comp = inventory["completeness_percent"].mean()
    print(f"  Total stations: {total}")
    print(f"  Andes stations: {n_andes}")
    print(f"  Orinoquia stations: {n_orino}")
    print(f"  Period available: {first_date} to {last_date}")
    print(f"  Mean completeness: {mean_comp:.1f}%")
    print("\nPROCESS COMPLETED.")


if __name__ == "__main__":
    main()

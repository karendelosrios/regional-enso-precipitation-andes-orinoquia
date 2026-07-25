"""
28_integrate_climate_indices.py
================================
Integrate all cleaned climate indices into dataset_monthly_integrated.csv.

Indices: PDO, AMO, MEI.v2, SOI, Nino1+2, Nino3, Nino3.4, Nino4
Each integrated with lags 0-6 (no overwrite of existing ONI columns).

Outputs:
  - Updated data/processed/dataset_monthly_integrated.csv
  - outputs/tables/advanced/climate_indices_quality_report.csv
  - outputs/tables/advanced/climate_indices_coverage.csv
"""

import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from config import DATA_RAW, DATA_PROCESSED, TABLES_DIR

TAB_ADV = TABLES_DIR / "advanced"
TAB_ADV.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("INTEGRANDO INDICES CLIMATICOS AL DATASET PRINCIPAL")
print("=" * 60)

# Load main dataset
ds = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
ds["time"] = pd.to_datetime(ds["time"])
ds = ds.sort_values("time").reset_index(drop=True)
print(f"Dataset principal: {len(ds)} filas, {ds.time.min().date()} a {ds.time.max().date()}")

# Existing index columns — we won't override these
existing_idx_cols = set(c for c in ds.columns if any(
    c.startswith(p) for p in ["oni", "pdo_", "amo_", "mei_", "soi_", "nino_", "emi_", "e_index_"]))

# Define indices to integrate
INDICES = [
    ("pdo_monthly.csv", "time", "pdo"),
    ("amo_monthly.csv", "time", "amo"),
    ("mei_monthly.csv", "time", "mei"),
    ("soi_monthly.csv", "time", "soi"),
    ("nino_regions.csv", "time", "nino12"),
]

NINO_COLS = ["nino12", "nino3", "nino34", "nino4"]
NINO_MERGED = False  # flag to avoid merging nino_regions multiple times

INDICES_DIR = DATA_RAW / "indices"

quality_rows = []
coverage_data = {}

new_cols_added = 0
skipped_cols = 0
lag_cols_added = 0

for fname, time_col, idx_name in INDICES:
    fpath = INDICES_DIR / fname
    if not fpath.exists():
        print(f"  NO ENCONTRADO: {fpath}")
        quality_rows.append({"indice": idx_name, "archivo": fname, "rows": 0,
                             "date_min": "", "date_max": "", "missing": 0,
                             "flag": "ARCHIVO_NO_ENCONTRADO"})
        continue

    raw = pd.read_csv(fpath)
    raw["time"] = pd.to_datetime(raw[time_col])

    # Special handling for nino_regions: merge all 4 Niño columns at once
    if "nino" in fname and not NINO_MERGED:
        merge_cols = ["time"] + [c for c in NINO_COLS if c in raw.columns]
        to_merge = raw[merge_cols].copy()
        n_raw = len(to_merge)
        date_min = to_merge.time.min().date()
        date_max = to_merge.time.max().date()

        for nc in NINO_COLS:
            if nc not in raw.columns:
                continue
            if nc in existing_idx_cols:
                print(f"  {nc}: ya existe en dataset, saltando")
                skipped_cols += 1
                continue

        ds = ds.merge(to_merge, on="time", how="left")
        if "time_y" in ds.columns:
            ds = ds.drop(columns=["time_y"])
        if "time_x" in ds.columns:
            ds = ds.rename(columns={"time_x": "time"})

        for nc in NINO_COLS:
            if nc not in raw.columns or nc in existing_idx_cols:
                continue
            for lag in range(1, 7):
                lag_col = f"{nc}_lag_{lag}"
                if lag_col not in ds.columns:
                    ds[lag_col] = ds[nc].shift(lag)
                    lag_cols_added += 1

        new_cols_added += len([c for c in NINO_COLS if c in raw.columns and c not in existing_idx_cols])
        NINO_MERGED = True

        quality_rows.append({"indice": idx_name, "archivo": fname,
                             "rows": n_raw, "date_min": str(date_min),
                             "date_max": str(date_max), "missing": 0,
                             "flag": "OK_MULTI-COL"})

        # Coverage for each nino col
        for nc in NINO_COLS:
            if nc not in raw.columns or nc in existing_idx_cols:
                continue
            coverage_data[nc] = {
                "indice": nc,
                "rows_origen": n_raw,
                "rows_en_dataset": len(ds),
                "rows_no_match": 0,
                "coverage_pct": round(n_raw / len(ds) * 100, 1),
            }

        print(f"  nino_regions: {n_raw} registros, {date_min} a {date_max}, "
              f"columnas={[c for c in NINO_COLS if c in raw.columns]}")
        continue
    elif "nino" in fname and NINO_MERGED:
        continue  # Skip subsequent nino_regions entries

    # Determine value column for non-nino indices
    val_cols = [c for c in raw.columns if c != "time" and c != time_col]
    if idx_name in raw.columns:
        val_col = idx_name
    else:
        val_col = val_cols[0] if val_cols else None

    if val_col is None:
        quality_rows.append({"indice": idx_name, "archivo": fname, "rows": 0,
                             "date_min": "", "date_max": "", "missing": 0,
                             "flag": "SIN_COLUMNA_NUMERICA"})
        continue
    raw = raw[["time", val_col]].dropna(subset=[val_col]).sort_values("time").reset_index(drop=True)

    n_raw = len(raw)
    date_min = raw.time.min().date()
    date_max = raw.time.max().date()
    n_missing = int(raw[val_col].isna().sum())

    # Check if this index already exists in dataset
    col_name = idx_name
    if col_name in existing_idx_cols:
        print(f"  {idx_name}: ya existe en dataset, saltando")
        quality_rows.append({"indice": idx_name, "archivo": fname,
                             "rows": n_raw, "date_min": str(date_min),
                             "date_max": str(date_max), "missing": n_missing,
                             "flag": "YA_EXISTE"})
        skipped_cols += 1
        continue

    # Merge base column
    ds = ds.merge(raw, on="time", how="left")
    # Rename to avoid _x/_y suffixes
    if val_col != col_name:
        ds = ds.rename(columns={val_col: col_name})
    else:
        # Drop the duplicate time column if it was added as time_y
        pass
    # Drop time_y if exists
    if "time_y" in ds.columns:
        ds = ds.drop(columns=["time_y"])
    if "time_x" in ds.columns:
        ds = ds.rename(columns={"time_x": "time"})

    # Create lags 0-6
    for lag in range(7):
        lag_col = f"{idx_name}_lag_{lag}"
        if lag == 0:
            continue  # base column is lag 0
        if lag_col in existing_idx_cols:
            continue
        # Also check if it was already created by another index
        if lag_col in ds.columns:
            continue
        ds[lag_col] = ds[col_name].shift(lag)
        lag_cols_added += 1

    quality_rows.append({"indice": idx_name, "archivo": fname,
                         "rows": n_raw, "date_min": str(date_min),
                         "date_max": str(date_max), "missing": n_missing,
                         "flag": "OK"})
    new_cols_added += 1

    # Collect coverage
    merged = raw.merge(ds[["time", col_name]], on="time", how="outer", indicator=True)
    coverage_data[idx_name] = {
        "indice": idx_name,
        "rows_origen": n_raw,
        "rows_en_dataset": int(merged["_merge"].isin(["both", "right_only"]).sum()),
        "rows_no_match": int((merged["_merge"] == "left_only").sum()),
        "coverage_pct": round(n_raw / len(ds) * 100, 1),
    }

    print(f"  {idx_name}: {n_raw} registros, {date_min} a {date_max}, lag_0..6 creados")

print(f"\nResumen: {new_cols_added} indices nuevos, {lag_cols_added} columnas lag creadas, {skipped_cols} omitidos")

# Save updated dataset
ds.to_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv", index=False)
print(f"Dataset actualizado guardado: dataset_monthly_integrated.csv ({len(ds)} filas, {len(ds.columns)} cols)")

# Quality report
quality_df = pd.DataFrame(quality_rows)
quality_df.to_csv(TAB_ADV / "climate_indices_quality_report.csv", index=False)
print(f"\nReporte de calidad: climate_indices_quality_report.csv")
print(quality_df.to_string(index=False))

# Coverage report
coverage_df = pd.DataFrame(list(coverage_data.values()))
coverage_df.to_csv(TAB_ADV / "climate_indices_coverage.csv", index=False)
print(f"\nCobertura: climate_indices_coverage.csv")
print(coverage_df.to_string(index=False))

print("\nPROCESO COMPLETADO.")

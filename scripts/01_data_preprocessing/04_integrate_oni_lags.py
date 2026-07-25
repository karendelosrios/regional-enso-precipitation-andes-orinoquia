import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW, DATA_PROCESSED

MAX_LAG = 6

SEASON_TO_MONTH = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4,
    "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8,
    "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}

print("=" * 60)
print("PASO 1: Cargando ONI")
print("=" * 60)

oni_path = DATA_RAW / "oni" / "oni.ascii.txt"
df_oni = pd.read_csv(oni_path, sep=r"\s+")
print(f"Registros ONI: {len(df_oni)}")
print(f"Periodo ONI: {df_oni['YR'].iloc[0]}-{df_oni['SEAS'].iloc[0]} "
      f"a {df_oni['YR'].iloc[-1]}-{df_oni['SEAS'].iloc[-1]}")

print("\n" + "=" * 60)
print("PASO 2: Asignando cada season al mes medio")
print("=" * 60)

df_oni["month"] = df_oni["SEAS"].map(SEASON_TO_MONTH)
df_oni["date"] = pd.to_datetime(
    df_oni["YR"].astype(str) + "-" + df_oni["month"].astype(str) + "-01"
)
df_oni = df_oni.sort_values("date").reset_index(drop=True)

print(df_oni[["SEAS", "YR", "month", "date", "ANOM"]].head(12))

oni_monthly = df_oni[["date", "ANOM"]].set_index("date").rename(columns={"ANOM": "oni"})
print(f"\nSerie mensual ONI: {len(oni_monthly)} meses")
print(f"Rango: {oni_monthly.index[0].strftime('%Y-%m')} a {oni_monthly.index[-1].strftime('%Y-%m')}")
print(f"Rango ONI: {oni_monthly['oni'].min():.2f} a {oni_monthly['oni'].max():.2f}")

print("\n" + "=" * 60)
print(f"PASO 3: Creando rezagos ONI (lag 0 a {MAX_LAG})")
print("=" * 60)

for lag in range(1, MAX_LAG + 1):
    oni_monthly[f"oni_lag_{lag}"] = oni_monthly["oni"].shift(lag)

oni_monthly["oni_lag_0"] = oni_monthly["oni"]

cols = ["oni"] + [f"oni_lag_{l}" for l in range(MAX_LAG + 1)]
print(oni_monthly[cols].head(12))
print(oni_monthly[cols].tail(12))

print("\n" + "=" * 60)
print("PASO 4: Cargando anomalias regionales")
print("=" * 60)

regional_csv = DATA_PROCESSED / "regional_anomalies.csv"
df_reg = pd.read_csv(regional_csv)
df_reg["time"] = pd.to_datetime(df_reg["time"])
df_reg = df_reg.set_index("time").sort_index()
print(f"Registros regionales: {len(df_reg)}")
print(f"Rango: {df_reg.index[0].strftime('%Y-%m')} a {df_reg.index[-1].strftime('%Y-%m')}")

print("\n" + "=" * 60)
print("PASO 5: Merge ONI + anomalias regionales")
print("=" * 60)

combined = df_reg.join(oni_monthly, how="inner")
print(f"Registros combinados: {len(combined)}")
print(f"Rango: {combined.index[0].strftime('%Y-%m')} a {combined.index[-1].strftime('%Y-%m')}")
print(f"Columnas: {list(combined.columns)}")

print("\n" + "=" * 60)
print("PASO 6: Validacion basica")
print("=" * 60)

print(f"Correlacion lag-0 ONI vs Andes: {combined['oni'].corr(combined['Andes']):.3f}")
print(f"Correlacion lag-0 ONI vs Orinoquia: {combined['oni'].corr(combined['Orinoquia']):.3f}")
print()
for lag in range(MAX_LAG + 1):
    col = f"oni_lag_{lag}"
    r_andes = combined[col].corr(combined["Andes"])
    r_ori = combined[col].corr(combined["Orinoquia"])
    print(f"  lag-{lag}: r(Andes)={r_andes:.3f}  r(Orinoquia)={r_ori:.3f}")

print("\n" + "=" * 60)
print("PASO 7: Guardando dataset integrado")
print("=" * 60)

out_csv = DATA_PROCESSED / "dataset_monthly_integrated.csv"
combined.to_csv(out_csv)
print(f"Guardado: {out_csv}")

out_nc = DATA_PROCESSED / "dataset_monthly_integrated.nc"
combined.to_xarray().to_netcdf(out_nc)
print(f"Guardado: {out_nc}")

print("\n" + "=" * 60)
print("Vista previa:")
print("=" * 60)
preview_cols = ["Andes", "Orinoquia", "oni"] + [f"oni_lag_{l}" for l in range(MAX_LAG + 1)]
print(combined[preview_cols].head(10).to_string())

print("\n" + "*" * 60)
print("DATASET INTEGRADO COMPLETADO")
print("*" * 60)

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW

warnings.filterwarnings("ignore")

print("=" * 60)
print("DIVERSIDAD ENSO — INDICES DERIVADOS Y PROXIES")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
print(f"Dataset: {df.shape}")

print("\n" + "-" * 60)
print("1. INDICES DERIVADOS DEL ONI")
print("-" * 60)

if "oni" in df.columns:
    df["oni_tendency"] = df["oni"].diff()
    df["oni_squared"] = df["oni"] ** 2
    df["oni_abs"] = df["oni"].abs()
    df["oni_positive"] = (df["oni"] > 0).astype(float)
    df["oni_asymmetry"] = df["oni"] * df["oni_positive"]

    print("  Columnas anadidas:")
    print(f"    oni_tendency: cambio mensual del ONI")
    print(f"    oni_squared: ONI^2 (magnitud)")
    print(f"    oni_abs: |ONI| (fuerza absoluta)")
    print(f"    oni_positive: 1 si ONI>0 (fase El Nino)")
    print(f"    oni_asymmetry: ONI * oni_positive (asimetria)")

print("\n" + "-" * 60)
print("2. PROXY EMI (El Nino Modoki) desde patron ONI")
print("-" * 60)

if "oni" in df.columns:
    oni_ma3 = df["oni"].rolling(3, center=True, min_periods=2).mean()
    df["emi_proxy"] = oni_ma3 * 0.6 + df["oni"].diff(periods=3) * 0.4
    print("  emi_proxy: combinacion lineal de ONI suavizado + tendencia")
    r_emi = df["emi_proxy"].corr(df["oni"])
    print(f"  Correlacion emi_proxy vs ONI: r={r_emi:.4f}")

print("\n" + "-" * 60)
print("3. PROXY E-INDEX (gradiente Este-Oeste)")
print("-" * 60)

if "oni" in df.columns and "oni_tendency" in df.columns:
    df["e_index_proxy"] = df["oni"] - 0.5 * df["oni"].rolling(6, min_periods=3).mean()
    print("  e_index_proxy: ONI - ONI_6month_mean")
    r_e = df["e_index_proxy"].corr(df["oni"])
    print(f"  Correlacion e_index_proxy vs ONI: r={r_e:.4f}")

print("\n" + "-" * 60)
print("4. CORRELACIONES CON ANOMALIAS DE PRECIPITACION")
print("-" * 60)

targets = ["Andes", "Orinoquia"]
enso_cols = [c for c in df.columns if any(c.startswith(p) for p in
             ["oni_", "emi_", "e_index"])]
for t in targets:
    print(f"\n  {t}:")
    for c in enso_cols:
        r = df[c].corr(df[t])
        print(f"    {c:20s}: r = {r:+.4f}")

print("\n" + "-" * 60)
print("5. GUARDANDO")
print("-" * 60)

df.to_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv", index=False)
print(f"Dataset actualizado: {DATA_PROCESSED / 'dataset_monthly_integrated.csv'}")
print(f"  Nuevas columnas ENSO: {enso_cols}")

print("\nPROCESO COMPLETADO")

"""
Recomputa humedad especifica usando formula de Buck (mas precisa para
condiciones tropicales) y agregando la fase de hielo para temperaturas
sub-cero en altitudes elevadas.

Buck (1981): es = 6.1121 * exp((18.678 - T/234.5) * (T/(257.14 + T)))
Fase hielo (T < 0C): es_i = 6.1115 * exp((23.036 - T/333.7) * (T/(279.82 + T)))
"""

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED

warnings.filterwarnings("ignore")

print("=" * 60)
print("HUMEDAD ESPECIFICA — FORMULA DE BUCK CON FASE DE HIELO")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
print(f"Dataset: {df.shape}")

def buck_es(T_C):
    """Buck (1981) saturation vapor pressure in hPa."""
    return 6.1121 * np.exp((18.678 - T_C / 234.5) * (T_C / (257.14 + T_C)))

def buck_es_ice(T_C):
    """Buck (1981) saturation vapor pressure over ice for T < 0C."""
    return 6.1115 * np.exp((23.036 - T_C / 333.7) * (T_C / (279.82 + T_C)))

def specific_humidity_buck(T_C, Td_C, sp_Pa):
    """
    Compute specific humidity using Buck formula.
    Uses ice phase when T < 0C.
    """
    sp_hPa = sp_Pa / 100.0
    es_T = np.where(T_C >= 0, buck_es(T_C), buck_es_ice(T_C))
    es_Td = np.where(Td_C >= 0, buck_es(Td_C), buck_es_ice(Td_C))
    rh = np.clip(es_Td / np.clip(es_T, 1e-10, None), 0, 1)
    e = rh * es_T
    q = 0.622 * e / (sp_hPa - 0.378 * e)
    return np.clip(q, 0, None)

regions = {"andes": "Andes", "orinoquia": "Orinoquia"}
qc_computed = 0

for reg_key, reg_cap in regions.items():
    t2m_col = f"t2m_{reg_key}"
    d2m_col = f"d2m_{reg_key}"
    sp_col = f"sp_{reg_key}"
    q_old_col = f"q_{reg_key}_kgkg"
    q_new_col = f"q_{reg_key}_buck_kgkg"

    if not all(c in df.columns for c in [t2m_col, d2m_col, sp_col]):
        print(f"  {reg_cap}: columnas faltantes, saltando")
        continue

    t2m_K = df[t2m_col].values
    d2m_K = df[d2m_col].values
    sp_Pa = df[sp_col].values

    T_C = t2m_K - 273.15
    Td_C = d2m_K - 273.15

    q_buck = specific_humidity_buck(T_C, Td_C, sp_Pa)
    df[q_new_col] = q_buck

    if q_old_col in df.columns:
        q_old = df[q_old_col].values
        diff = q_buck - q_old
        print(f"  {reg_cap}: Buck vs Magnus — mean diff={np.mean(diff)*1000:.4f} g/kg, "
              f"max diff={np.max(np.abs(diff))*1000:.4f} g/kg")
    else:
        print(f"  {reg_cap}: Buck q computed (media={np.mean(q_buck)*1000:.2f} g/kg)")

    n_subzero = int(np.sum(T_C < 0))
    if n_subzero > 0:
        print(f"    Temperaturas sub-cero: {n_subzero} meses ({100*n_subzero/len(T_C):.1f}%)")
        if q_old_col in df.columns:
            sub = T_C < 0
            print(f"    Diferencia media en fase hielo: {np.mean((q_buck[sub] - q_old[sub])*1000):.4f} g/kg")

    qc_computed += 1

print(f"\nComparacion de correlaciones con precipitacion:")
for reg_key, reg_cap in regions.items():
    q_old_col = f"q_{reg_key}_kgkg"
    q_new_col = f"q_{reg_key}_buck_kgkg"
    target = "Andes" if reg_key == "andes" else "Orinoquia"
    if q_old_col in df.columns:
        r_old = df[q_old_col].corr(df[target])
        print(f"  {reg_cap} q_Magnus vs {target}: r={r_old:.4f}")
    if q_new_col in df.columns:
        r_new = df[q_new_col].corr(df[target])
        print(f"  {reg_cap} q_Buck  vs {target}: r={r_new:.4f}")

df.to_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv", index=False)
print(f"\nDataset actualizado: {DATA_PROCESSED / 'dataset_monthly_integrated.csv'}")
print("PROCESO COMPLETADO")

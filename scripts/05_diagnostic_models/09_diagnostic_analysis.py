import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR

warnings.filterwarnings("ignore")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DIAGNOSTICO ESTADISTICO")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

targets = ["Andes", "Orinoquia"]
predictors = [c for c in df.columns if c not in ["time", "month", "spatial_ref"]]

print(f"\nDataset: {df.shape[0]} meses, {df.shape[1]} columnas")
print(f"Periodo: {df['time'].min().date()} a {df['time'].max().date()}")
print(f"Targets: {targets}")
print(f"Predictores: {len(predictors)}")

split_date = "2011-01-01"
df_train = df[df["time"] < split_date].copy()
df_test = df[df["time"] >= split_date].copy()
print(f"\nTrain: {df_train.shape[0]} meses (1981-2010)")
print(f"Test:  {df_test.shape[0]} meses (2011-2026)")

print("\n" + "-" * 60)
print("1. ESTADISTICAS DESCRIPTIVAS")
print("-" * 60)
for t in targets:
    s = df[t]
    print(f"\n{t}: media={s.mean():.2f}, std={s.std():.2f}, "
          f"min={s.min():.2f}, max={s.max():.2f}, "
          f"skew={s.skew():.2f}, kurt={s.kurtosis():.2f}")

print(f"\n  ONI: media={df['oni'].mean():.2f}, std={df['oni'].std():.2f}, "
      f"min={df['oni'].min():.2f}, max={df['oni'].max():.2f}")

print("\n" + "-" * 60)
print("2. CORRELACION CON ONI (LAGS 0-6)")
print("-" * 60)
oni_cols = [c for c in df.columns if c.startswith("oni")]
for t in targets:
    print(f"\n  {t}:")
    for oc in oni_cols:
        r = df[t].corr(df[oc])
        n = df[[t, oc]].dropna().shape[0]
        t_stat = r * np.sqrt((n - 2) / (1 - r**2)) if abs(r) < 1 else 0
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 2)) if abs(r) < 1 else 0
        np.random.seed(42)
        boot_r = []
        for _ in range(1000):
            idx = np.random.choice(n, n)
            boot_r.append(df[t].iloc[idx].corr(df[oc].iloc[idx]))
        ci_low, ci_high = np.percentile(boot_r, [2.5, 97.5])
        stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        print(f"    {oc}: r = {r:+.4f} {stars}  p={p_val:.4f}  CI95=[{ci_low:.4f}, {ci_high:.4f}]  n={n}")

print("\n" + "-" * 60)
print("3. CORRELACION CON VARIABLES ERA5")
print("-" * 60)
era5_cols = [c for c in df.columns if any(c.startswith(v) for v in
             ["t2m_", "d2m_", "u10_", "v10_", "msl_", "sp_", "q_"])]
for t in targets:
    print(f"\n  {t}:")
    region_prefix = t.lower()
    region_era5 = [c for c in era5_cols if region_prefix in c]
    for ec in region_era5:
        r = df[t].corr(df[ec])
        n = df[[t, ec]].dropna().shape[0]
        t_stat = r * np.sqrt((n - 2) / (1 - r**2)) if abs(r) < 1 else 0
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 2)) if abs(r) < 1 else 0
        np.random.seed(42)
        boot_r = []
        for _ in range(1000):
            idx = np.random.choice(n, n)
            boot_r.append(df[t].iloc[idx].corr(df[ec].iloc[idx]))
        ci_low, ci_high = np.percentile(boot_r, [2.5, 97.5])
        stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        print(f"    {ec}: r = {r:+.4f} {stars}  p={p_val:.4f}  CI95=[{ci_low:.4f}, {ci_high:.4f}]  n={n}")

print("\n" + "-" * 60)
print("4. MATRIZ DE CORRELACION (SELECTORES CLAVE)")
print("-" * 60)
key_cols = (
    targets
    + ["oni", "oni_lag_1", "oni_lag_3"]
    + [c for c in era5_cols if "andes" in c][:6]
)
corr = df[key_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Matriz de Correlacion - Variables Clave", fontsize=14)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "correlation_matrix.png", dpi=150)
print(f"  Guardado: {FIGURES_DIR / 'correlation_matrix.png'}")

print("\n" + "-" * 60)
print("5. ESTACIONALIDAD")
print("-" * 60)
month = df["time"].dt.month
monthly_stats = df.groupby(month)[targets].agg(["mean", "std"])
for t in targets:
    print(f"\n  {t}:")
    for m in range(1, 13):
        row = monthly_stats.loc[m, t]
        print(f"    Mes {m:2d}: media={row['mean']:.3f}, std={row['std']:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for idx, t in enumerate(targets):
    monthly = df.groupby("month")[t]
    means = monthly.mean()
    stds = monthly.std()
    axes[idx].bar(range(1, 13), means, yerr=stds, capsize=4,
                  color=["C0", "C1"][idx], alpha=0.7)
    axes[idx].axhline(0, color="gray", linestyle="--", linewidth=0.5)
    axes[idx].set_title(f"{t}", fontsize=13)
    axes[idx].set_xlabel("Mes")
    axes[idx].set_ylabel("Anomalia estandarizada")
    axes[idx].set_xticks(range(1, 13))
plt.suptitle("Ciclo Anual de Anomalias de Precipitacion", fontsize=14)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "seasonal_cycle.png", dpi=150)
print(f"\n  Guardado: {FIGURES_DIR / 'seasonal_cycle.png'}")

print("\n" + "-" * 60)
print("6. AUTOCORRELACION")
print("-" * 60)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for idx, t in enumerate(targets):
    pd.plotting.autocorrelation_plot(df[t], ax=axes[idx])
    axes[idx].set_title(f"{t}", fontsize=13)
    axes[idx].set_xlabel("Lag (meses)")
    axes[idx].set_ylabel("Autocorrelacion")
plt.suptitle("Funcion de Autocorrelacion", fontsize=14)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "autocorrelation.png", dpi=150)
print(f"  Guardado: {FIGURES_DIR / 'autocorrelation.png'}")

print("\n" + "-" * 60)
print("7. DIAGNOSTICO DE MULTICOLINEALIDAD (VIF)")
print("-" * 60)
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tools.tools import add_constant

    model_cols = ["oni", "oni_lag_1", "oni_lag_3"]
    model_cols += [c for c in era5_cols if "andes" in c]
    X = df[model_cols].dropna()
    X_const = add_constant(X)

    vif_data = pd.DataFrame()
    vif_data["variable"] = X_const.columns
    vif_data["VIF"] = [
        variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])
    ]
    print(f"\n  VIF (Factor de Inflacion de Varianza):")
    print(vif_data.to_string(index=False))
except ImportError:
    print("  statsmodels no disponible, omitiendo VIF")

print("\n" + "=" * 60)
print("DIAGNOSTICO COMPLETADO")
print("=" * 60)

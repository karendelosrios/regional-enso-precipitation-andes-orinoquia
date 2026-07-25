"""
29_model_comparison_oni_vs_multiindex.py
=========================================
Compare ONI-only vs multi-index correlation and seasonal model performance.

Outputs:
  - outputs/tables/advanced/correlations_all_indices_clean.csv
  - outputs/tables/advanced/model_comparison_oni_vs_multiindex.csv
  - outputs/figures/advanced/fig_multiindex_delta_r2.png
"""

import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

plt.switch_backend("Agg")
np.random.seed(42)

OUT_DIR = FIGURES_DIR / "advanced"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TAB_ADV = TABLES_DIR / "advanced"
TAB_ADV.mkdir(parents=True, exist_ok=True)

COLORS = {"Andes": "#2E86AB", "Orinoquia": "#A23B72"}
SEASONS = ["DJF", "MAM", "JJA", "SON"]

# ===========================================================================
# 1. LOAD DATA
# ===========================================================================
print("=" * 60)
print("1. CARGANDO DATOS")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

def season(m):
    return "DJF" if m in [12, 1, 2] else "MAM" if m in [3, 4, 5] else "JJA" if m in [6, 7, 8] else "SON"

df["season"] = df["month"].apply(season)
df["season_year"] = df["year"].copy()
df.loc[(df["month"] == 12) & (df["season"] == "DJF"), "season_year"] = df["year"] + 1

print(f"  Dataset: {len(df)} filas, {len(df.columns)} columnas")
print(f"  Rango: {df.time.min().date()} a {df.time.max().date()}")

# ===========================================================================
# 2. CORRELATIONS: ONI vs MULTI-INDEX
# ===========================================================================
print("\n" + "=" * 60)
print("2. CORRELACIONES ONI vs MULTI-INDEX")
print("=" * 60)

# Define index groups
ONI_COLS = ["oni"] + [f"oni_lag_{i}" for i in range(1, 7)]
MULTI_COLS = ONI_COLS + ["pdo", "amo", "mei", "soi",
                          "nino12", "nino3", "nino34", "nino4"]
MULTI_LAG_COLS = MULTI_COLS + [f"{c}_lag_{i}" for c in ["pdo", "amo", "mei", "soi",
                                                          "nino12", "nino3", "nino34", "nino4"]
                                for i in range(1, 7)]

# Ensure all columns exist
MULTI_COLS = [c for c in MULTI_COLS if c in df.columns]
MULTI_LAG_COLS = [c for c in MULTI_LAG_COLS if c in df.columns]

corr_results = []
for region in ["Andes", "Orinoquia"]:
    for season in ["annual"] + SEASONS:
        if season == "annual":
            sdf = df
        else:
            sdf = df[df["season"] == season]

        for col_list, group_name in [(ONI_COLS, "ONI-only"), (MULTI_LAG_COLS, "Multi-index")]:
            col_list_filtered = [c for c in col_list if c in sdf.columns]
            best_r = 0
            best_col = ""
            best_p = 1
            for col in col_list_filtered:
                valid = sdf[region].notna() & sdf[col].notna()
                if valid.sum() < 30:
                    continue
                r, p = pearsonr(sdf[region][valid].values.astype(float),
                                sdf[col][valid].values.astype(float))
                if abs(r) > abs(best_r):
                    best_r, best_col, best_p = r, col, p

            corr_results.append({
                "region": region, "season": season, "group": group_name,
                "best_r": round(best_r, 4), "best_p": best_p,
                "best_predictor": best_col, "n": len(sdf),
            })

corr_df = pd.DataFrame(corr_results)
corr_df.to_csv(TAB_ADV / "correlations_all_indices_clean.csv", index=False)
print("\nCorrelaciones maximas por grupo:")
print(corr_df.to_string(index=False))

# ===========================================================================
# 3. SEASONAL MODELS: ONI-ONLY vs MULTI-INDEX (WALK-FORWARD)
# ===========================================================================
print("\n" + "=" * 60)
print("3. MODELOS ESTACIONALES CON WALK-FORWARD")
print("=" * 60)

# Define predictor sets: use base + lag_1 + lag_2 (most informative, avoids overfitting)
ONI_PREDICTORS = sorted([c for c in ONI_COLS if c in df.columns and c != "oni_lag_0"])
# Multi-index: best per family (lag 1-2) + ONI family to keep dimensionality manageable
MULTI_FAMILY_BASE = ["pdo", "amo", "mei", "soi", "nino12", "nino3", "nino34", "nino4"]
MULTI_PREDICTORS = list(ONI_PREDICTORS)  # start with ONI family
for base in MULTI_FAMILY_BASE:
    if base in df.columns:
        MULTI_PREDICTORS.append(base)
    for lag in [1, 2]:
        lc = f"{base}_lag_{lag}"
        if lc in df.columns:
            MULTI_PREDICTORS.append(lc)

# Remove target-like columns
for bad in ["Andes", "Orinoquia", "oni_lag_0"]:
    while bad in ONI_PREDICTORS:
        ONI_PREDICTORS.remove(bad)
    while bad in MULTI_PREDICTORS:
        MULTI_PREDICTORS.remove(bad)

print(f"  Predictores ONI-only: {len(ONI_PREDICTORS)}")
print(f"  Predictores Multi-index: {len(MULTI_PREDICTORS)}")

model_results = []
for region in ["Andes", "Orinoquia"]:
    for season in SEASONS:
        sdf = df[df["season"] == season].sort_values("time").reset_index(drop=True)
        if len(sdf) < 60:
            continue

        for pred_set, model_name in [(ONI_PREDICTORS, "ONI-only"),
                                      (MULTI_PREDICTORS, "Multi-index")]:
            pred_available = [p for p in pred_set if p in sdf.columns]

            # Walk-forward: train on expanding window
            n = len(sdf)
            min_train = 60
            preds = []
            actuals = []

            for i in range(min_train, n):
                train = sdf.iloc[:i].dropna(subset=pred_available + [region])
                if len(train) < 30:
                    continue
                test_row = sdf.iloc[i:i + 1]
                if test_row[pred_available + [region]].isna().any(axis=1).iloc[0]:
                    continue

                X_train = train[pred_available].values.astype(float)
                y_train = train[region].values.astype(float)
                X_test = test_row[pred_available].values.astype(float).reshape(1, -1)
                y_test = float(test_row[region].values[0])

                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)

                if model_name == "ONI-only":
                    model = Ridge(alpha=1.0, random_state=42)
                else:
                    model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=10000)
                model.fit(X_train_s, y_train)
                y_pred = float(model.predict(X_test_s)[0])

                preds.append(y_pred)
                actuals.append(y_test)

            if len(preds) < 20:
                continue

            preds = np.array(preds)
            actuals = np.array(actuals)
            r2 = 1 - np.sum((actuals - preds) ** 2) / np.sum((actuals - actuals.mean()) ** 2)
            rmse = np.sqrt(np.mean((actuals - preds) ** 2))
            mae = np.mean(np.abs(actuals - preds))

            model_results.append({
                "region": region, "season": season, "model": model_name,
                "R2_walkforward": round(r2, 4), "RMSE_walkforward": round(rmse, 4),
                "MAE_walkforward": round(mae, 4), "n_test": len(preds),
            })
            print(f"  {region} / {season} / {model_name}: R2={r2:.4f}, RMSE={rmse:.4f}, n={len(preds)}")

model_df = pd.DataFrame(model_results)
model_df.to_csv(TAB_ADV / "model_comparison_oni_vs_multiindex.csv", index=False)
print(f"\nResultados guardados en model_comparison_oni_vs_multiindex.csv")

# ===========================================================================
# 4. FIGURE: DELTA R2
# ===========================================================================
print("\n" + "=" * 60)
print("4. FIGURA: COMPARACION R2")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, region in zip(axes, ["Andes", "Orinoquia"]):
    sub = model_df[model_df["region"] == region]
    x = np.arange(len(SEASONS))
    width = 0.35
    oni_r2 = [sub[(sub["season"] == s) & (sub["model"] == "ONI-only")]["R2_walkforward"].values[0]
              if len(sub[(sub["season"] == s) & (sub["model"] == "ONI-only")]) > 0 else np.nan
              for s in SEASONS]
    multi_r2 = [sub[(sub["season"] == s) & (sub["model"] == "Multi-index")]["R2_walkforward"].values[0]
                if len(sub[(sub["season"] == s) & (sub["model"] == "Multi-index")]) > 0 else np.nan
                for s in SEASONS]

    bars1 = ax.bar(x - width / 2, oni_r2, width, label="ONI-only", color="#1f77b4", alpha=0.8)
    bars2 = ax.bar(x + width / 2, multi_r2, width, label="Multi-index", color="#d62728", alpha=0.8)

    # Annotate delta
    for i, (o, m) in enumerate(zip(oni_r2, multi_r2)):
        if not np.isnan(o) and not np.isnan(m):
            delta = m - o
            ax.annotate(f"{delta:+.3f}", (x[i], max(o, m) + 0.02),
                        ha="center", fontsize=8, fontweight="bold",
                        color="#2ca02c" if delta > 0 else "#d62728")

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(SEASONS)
    ax.set_ylabel("R² walk-forward")
    ax.set_title(f"{region}")
    ax.legend(fontsize=9)
    ax.set_ylim(min(min(oni_r2), min(multi_r2)) - 0.1, max(max(oni_r2), max(multi_r2)) + 0.15)

plt.suptitle("Comparacion ONI-only vs Multi-index: R² por estacion\n(delta R² anotado sobre barras)",
             fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_multiindex_delta_r2.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: fig_multiindex_delta_r2.png")

# Print final comparison
print("\n" + "=" * 60)
print("RESUMEN DE COMPARACION")
print("=" * 60)
pivot = model_df.pivot_table(index=["region", "season"], columns="model",
                               values=["R2_walkforward", "RMSE_walkforward"])
print(pivot.to_string())
print("\nPROCESO COMPLETADO.")

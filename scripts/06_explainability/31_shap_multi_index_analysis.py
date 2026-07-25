import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

import xgboost as xgb
import shap

from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

np.random.seed(42)
FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV.mkdir(parents=True, exist_ok=True)
TAB_ADV.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("SCRIPT 31: SHAP MULTI-INDEX — WALK-FORWARD + SHAP PARA TODOS LOS MODELOS")
print("=" * 60)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n1. CARGANDO DATOS")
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

print(f"  Dataset: {df.shape[0]} meses, {df.shape[1]} columnas")
print(f"  Rango: {df['time'].min()} a {df['time'].max()}")

# ============================================================================
# 2. DEFINE PREDICTOR SETS
# ============================================================================
print("\n2. DEFINICION DE PREDICTORES")

era5_base = ["t2m", "d2m", "u10", "v10", "msl", "sp", "q"]

# ONI-only: ONI + lags (lag_0 already in oni column)
oni_predictors = ["oni"] + [f"oni_lag_{i}" for i in range(1, 7)]

# Multi-index: all climate indices + lags + derived ONI
index_prefixes = ["oni", "pdo", "amo", "mei", "soi", "nino12", "nino3", "nino34", "nino4"]
multi_index_predictors = []
for p in index_prefixes:
    multi_index_predictors.append(p)
    for i in range(1, 7):
        col = f"{p}_lag_{i}"
        if col in df.columns:
            multi_index_predictors.append(col)
for c in ["oni_abs", "oni_squared", "oni_asymmetry", "oni_tendency", "oni_positive"]:
    if c in df.columns:
        multi_index_predictors.append(c)

# Remove target-like
for bad in ["Andes", "Orinoquia"]:
    while bad in oni_predictors: oni_predictors.remove(bad)
    while bad in multi_index_predictors: multi_index_predictors.remove(bad)

def build_predictors(region, predictor_list):
    era5_cols = [f"{v}_{region}" for v in era5_base]
    era5_cols = [c for c in era5_cols if c in df.columns]
    return [c for c in predictor_list + era5_cols if c in df.columns]

targets = {"Andes": "Andes", "Orinoquia": "Orinoquia"}
print(f"  Predictores ONI-only: {len(oni_predictors)}")
print(f"  Predictores multi-index: {len(multi_index_predictors)}")

# ============================================================================
# 3. WALK-FORWARD VALIDATION
# ============================================================================
print("\n3. WALK-FORWARD VALIDATION")

SEASONS = ["DJF", "MAM", "JJA", "SON"]
MIN_TRAIN = 60
all_wf_results = []

for region_key, region_col in targets.items():
    region = region_key.lower()
    print(f"\n  --- {region_key} ---")

    for pred_set, set_name in [(oni_predictors, "ONI_only"),
                                (multi_index_predictors, "MultiIndex")]:
        pred_available = build_predictors(region, pred_set)
        if len(pred_available) < 3:
            continue

        # --- Annual walk-forward ---
        n = len(df)
        preds = []; actuals = []
        for i in range(MIN_TRAIN, n):
            train = df.iloc[:i].dropna(subset=pred_available + [region_col])
            if len(train) < 30:
                continue
            test_row = df.iloc[i:i+1]
            if test_row[pred_available + [region_col]].isna().any(axis=1).iloc[0]:
                continue

            X_train = train[pred_available].values.astype(float)
            y_train = train[region_col].values.astype(float)
            X_test = test_row[pred_available].values.astype(float).reshape(1, -1)
            y_test = float(test_row[region_col].values[0])

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            model = Ridge(alpha=1.0, random_state=42)
            model.fit(X_train_s, y_train)
            y_pred = float(model.predict(X_test_s)[0])
            preds.append(y_pred); actuals.append(y_test)

        if len(preds) >= 20:
            preds_a = np.array(preds); actuals_a = np.array(actuals)
            r2 = 1 - np.sum((actuals_a - preds_a)**2) / np.sum((actuals_a - actuals_a.mean())**2)
            rmse = np.sqrt(np.mean((actuals_a - preds_a)**2))
            all_wf_results.append({
                "region": region_key, "season": "Annual", "predictor_set": set_name,
                "model": "Ridge_WF", "R2_walkforward": round(r2, 4),
                "RMSE_walkforward": round(rmse, 4), "n_test": len(preds),
            })
            print(f"    {set_name} / Ridge WF Annual: R2={r2:.4f}, n={len(preds)}")

        # --- Seasonal walk-forward ---
        for season in SEASONS:
            sdf = df[df["season"] == season].sort_values("time").reset_index(drop=True)
            if len(sdf) < MIN_TRAIN:
                continue
            preds = []; actuals = []
            for i in range(MIN_TRAIN, len(sdf)):
                train = sdf.iloc[:i].dropna(subset=pred_available + [region_col])
                if len(train) < 30:
                    continue
                test_row = sdf.iloc[i:i+1]
                if test_row[pred_available + [region_col]].isna().any(axis=1).iloc[0]:
                    continue

                X_train = train[pred_available].values.astype(float)
                y_train = train[region_col].values.astype(float)
                X_test = test_row[pred_available].values.astype(float).reshape(1, -1)
                y_test = float(test_row[region_col].values[0])

                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)

                model = Ridge(alpha=1.0, random_state=42)
                model.fit(X_train_s, y_train)
                y_pred = float(model.predict(X_test_s)[0])
                preds.append(y_pred); actuals.append(y_test)

            if len(preds) >= 10:
                preds_a = np.array(preds); actuals_a = np.array(actuals)
                r2 = 1 - np.sum((actuals_a - preds_a)**2) / np.sum((actuals_a - actuals_a.mean())**2)
                rmse = np.sqrt(np.mean((actuals_a - preds_a)**2))
                all_wf_results.append({
                    "region": region_key, "season": season, "predictor_set": set_name,
                    "model": "Ridge_WF", "R2_walkforward": round(r2, 4),
                    "RMSE_walkforward": round(rmse, 4), "n_test": len(preds),
                })
                print(f"    {set_name} / Ridge WF {season}: R2={r2:.4f}, n={len(preds)}")

wf_df = pd.DataFrame(all_wf_results)
wf_df.to_csv(TAB_ADV / "shap_walkforward_comparison.csv", index=False)
print(f"\n  Walk-forward results: {TAB_ADV / 'shap_walkforward_comparison.csv'}")

# ============================================================================
# 4. FULL-TRAIN MODELS + SHAP (para interpretabilidad con todos los datos)
# ============================================================================
print("\n4. MODELOS FULL-TRAIN + SHAP")

split_date = "2011-01-01"
tscv_shap_results = []

models_config = [
    ("Ridge", Ridge(random_state=42),
     {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}, "linear"),
    ("ElasticNet", ElasticNet(max_iter=10000, random_state=42),
     {"alpha": [0.01, 0.1, 1.0, 10.0], "l1_ratio": [0.1, 0.5, 0.9]}, "linear"),
    ("RF", RandomForestRegressor(random_state=42, n_jobs=-1),
     {"n_estimators": [100, 200], "max_depth": [5, 10, 15],
      "min_samples_leaf": [5, 10]}, "tree"),
    ("XGBoost", xgb.XGBRegressor(random_state=42, verbosity=0),
     {"n_estimators": [100, 200], "max_depth": [3, 6],
      "learning_rate": [0.01, 0.1], "subsample": [0.8, 1.0]}, "tree"),
]

for region_key, region_col in targets.items():
    region = region_key.lower()
    print(f"\n  --- {region_key} ---")

    for pred_set, set_name in [(oni_predictors, "ONI_only"),
                                (multi_index_predictors, "MultiIndex")]:
        pred_available = build_predictors(region, pred_set)
        if len(pred_available) < 3:
            continue

        train_mask = df["time"] < split_date
        test_mask = df["time"] >= split_date

        train_df = df[train_mask][[region_col] + pred_available].dropna()
        test_df = df[test_mask][[region_col] + pred_available].dropna()

        if len(train_df) < 60 or len(test_df) < 10:
            continue

        X_train_raw = train_df[pred_available].values
        y_train = train_df[region_col].values
        X_test_raw = test_df[pred_available].values
        y_test = test_df[region_col].values

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        for model_name, model, param_grid, model_type in models_config:
            from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
            tscv = TimeSeriesSplit(n_splits=5)
            gs = GridSearchCV(model, param_grid, cv=tscv,
                              scoring="neg_mean_squared_error", n_jobs=1)
            gs.fit(X_train, y_train)
            best = gs.best_estimator_

            y_pred = best.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            tscv_shap_results.append({
                "region": region_key, "predictor_set": set_name,
                "model": model_name, "R2_test": round(r2, 4),
                "RMSE_test": round(rmse, 4), "n_test": len(y_test),
            })

            print(f"    {set_name} / {model_name}: R2={r2:.4f}")

            # ---- SHAP ----
            feat_names = pred_available
            try:
                if model_type == "tree":
                    explainer = shap.TreeExplainer(best)
                    shap_values = explainer.shap_values(X_test)
                else:
                    explainer = shap.LinearExplainer(best, X_train)
                    shap_values = explainer.shap_values(X_test)

                # Summary plot
                plt.figure(figsize=(10, 7))
                shap.summary_plot(shap_values, X_test,
                                  feature_names=feat_names,
                                  show=False, max_display=12)
                plt.title(f"SHAP - {model_name} - {region_key} ({set_name})", fontsize=13)
                plt.tight_layout()
                out = FIG_ADV / f"shap_{model_name}_{region_key}_{set_name}_summary.png"
                plt.savefig(out, dpi=150, bbox_inches="tight")
                plt.close()

                # Bar plot
                shap_abs_mean = np.abs(shap_values).mean(axis=0)
                bar_idx = np.argsort(shap_abs_mean)[::-1][:12]
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.barh(range(len(bar_idx)), shap_abs_mean[bar_idx][::-1], color="#1f77b4")
                ax.set_yticks(range(len(bar_idx)))
                ax.set_yticklabels([feat_names[i] for i in bar_idx][::-1], fontsize=8)
                ax.set_xlabel("mean |SHAP value|")
                ax.set_title(f"SHAP Feature Importance - {model_name} - {region_key} ({set_name})")
                plt.tight_layout()
                out_bar = FIG_ADV / f"shap_{model_name}_{region_key}_{set_name}_bar.png"
                fig.savefig(out_bar, dpi=150, bbox_inches="tight")
                plt.close()

                # Top 2 dependence plots (only for tree models — cleaner)
                if model_type == "tree":
                    for rank, fi in enumerate(bar_idx[:2]):
                        feat_name = feat_names[fi]
                        shap.dependence_plot(fi, shap_values, X_test,
                                             feature_names=feat_names, show=False)
                        out_dep = FIG_ADV / f"shap_{model_name}_{region_key}_{set_name}_dep_{rank+1}_{feat_name}.png"
                        plt.savefig(out_dep, dpi=150, bbox_inches="tight")
                        plt.close()

                print(f"      SHAP -> {model_name} ({set_name}) OK")

            except Exception as e:
                print(f"      SHAP fallo para {model_name} ({set_name}): {e}")

shap_df = pd.DataFrame(tscv_shap_results)
shap_df.to_csv(TAB_ADV / "shap_model_performance.csv", index=False)
print(f"\n  SHAP model results: {TAB_ADV / 'shap_model_performance.csv'}")

# ============================================================================
# 5. COMPARISON TABLE
# ============================================================================
print("\n5. TABLA COMPARATIVA")

pivot = shap_df.pivot_table(
    index=["region", "model"], columns="predictor_set",
    values="R2_test"
).reset_index()
for col in ["ONI_only", "MultiIndex"]:
    if col not in pivot.columns:
        pivot[col] = 0
pivot["delta_R2"] = pivot["MultiIndex"] - pivot["ONI_only"]
pivot = pivot.sort_values("delta_R2", ascending=False)
print(pivot.to_string())

out_csv = TAB_ADV / "shap_multi_index_model_comparison.csv"
pivot.to_csv(out_csv, index=False)
print(f"\n  Tabla guardada: {out_csv}")

# ============================================================================
# 6. FIGURES
# ============================================================================
print("\n6. FIGURAS")

# Fig 1: Delta R2 bar
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(pivot))
colors_bar = ["#2E86AB" if d >= 0 else "#A23B72" for d in pivot["delta_R2"]]
ax.bar(x, pivot["delta_R2"], 0.5, color=colors_bar, alpha=0.8)
ax.axhline(0, color="gray", linewidth=0.5)
ax.set_xticks(x)
labels = [f"{r['region']}-{r['model']}" for _, r in pivot.iterrows()]
ax.set_xticklabels(labels, fontsize=8, rotation=45, ha="right")
ax.set_ylabel("R² (MultiIndex - ONI_only)")
ax.set_title("Ganancia al usar Multi-Index vs ONI-only", fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_ADV / "fig31_delta_r2_multiindex.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: fig31_delta_r2_multiindex.png")

# Fig 2: R2 grouped bar per region
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, region in zip(axes, ["Andes", "Orinoquia"]):
    sub = shap_df[shap_df["region"] == region]
    models_list = sub["model"].unique()
    x = np.arange(len(models_list))
    width = 0.3
    for i, pset in enumerate(["ONI_only", "MultiIndex"]):
        vals = []
        for m in models_list:
            match = sub[(sub["model"] == m) & (sub["predictor_set"] == pset)]["R2_test"]
            vals.append(match.values[0] if len(match) > 0 else 0)
        ax.bar(x + i * width, vals, width, label=pset, alpha=0.8)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(models_list)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_ylabel("R² test")
    ax.set_title(region)
    ax.legend(fontsize=8)
plt.suptitle("Comparación ONI-only vs Multi-Index por Modelo", fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_ADV / "fig31_r2_comparison.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: fig31_r2_comparison.png")

# Fig 3: Walk-forward R2 comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, region in zip(axes, ["Andes", "Orinoquia"]):
    sub = wf_df[(wf_df["region"] == region) & (wf_df["season"] != "Annual")]
    seasons_plot = sub["season"].unique()
    x = np.arange(len(seasons_plot))
    width = 0.3
    for i, pset in enumerate(["ONI_only", "MultiIndex"]):
        vals = []
        for s in seasons_plot:
            match = sub[(sub["predictor_set"] == pset) & (sub["season"] == s)]["R2_walkforward"]
            vals.append(match.values[0] if len(match) > 0 else np.nan)
        ax.bar(x + i * width, vals, width, label=pset, alpha=0.8)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(seasons_plot)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_ylabel("R² walk-forward")
    ax.set_title(region)
    ax.legend(fontsize=8)
plt.suptitle("Walk-Forward: ONI-only vs Multi-Index", fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_ADV / "fig31_walkforward_comparison.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: fig31_walkforward_comparison.png")

# ============================================================================
# 7. SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("RESUMEN DE ARCHIVOS GENERADOS")
print("=" * 60)
for f in sorted(FIG_ADV.glob("shap_*.png")):
    print(f"  {f.name}")
for f in sorted(FIG_ADV.glob("fig31_*.png")):
    print(f"  {f.name}")
for f in sorted(TAB_ADV.glob("shap_*.csv")):
    print(f"  {f.name}")
print(f"  shap_walkforward_comparison.csv")
print("\nPROCESO COMPLETADO.")

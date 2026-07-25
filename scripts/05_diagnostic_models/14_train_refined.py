import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

print("=" * 60)
print("MODELOS REFINADOS — GAM, SELECCION, ESTACIONAL, WALK-FORWARD")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
print(f"Dataset: {df.shape}, {df.time.values[0]} a {df.time.values[-1]}")

TARGETS = {"Andes": "Andes", "Orinoquia": "Orinoquia"}
SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
BASIC_FEATS = ["oni", "oni_lag_1", "oni_lag_2", "oni_lag_3", "oni_lag_4", "oni_lag_5", "oni_lag_6", "oni_lag_0"]
ERA5_FEATS_MAP = {"t2m": "t2m", "d2m": "d2m", "u10": "u10", "v10": "v10", "msl": "msl", "sp": "sp", "q": "q"}

def _get_feature_groups(region):
    region_short = region.lower()
    era5 = [f"{v}_{region_short}_kgkg" if v == "q" else f"{v}_{region_short}" for v in ERA5_FEATS_MAP.values()]
    topo = [f"elev_{region_short}_m", f"slope_{region_short}_deg"]
    geo = [c for c in df.columns if any(c.startswith(f"{p}_{region_short}_") for p in ["elev", "slope", "tri", "aspect"])]
    geo = [c for c in geo if c not in topo]
    oni_cols = [c for c in BASIC_FEATS if c in df.columns]
    requested = oni_cols + era5 + topo + geo
    missing = [c for c in requested if c not in df.columns]
    if missing:
        print(f"  Omitiendo predictores no disponibles para {region}: {missing}")
    return [c for c in requested if c in df.columns]

print("\n" + "=" * 60)
print("1. SELECCION DE FEATURES POR REGION")
print("=" * 60)

results = []

for region_name, target_col in TARGETS.items():
    print(f"\n--- {region_name} ---")
    region_key = region_name.lower()
    y = df[target_col].values
    X_cols = _get_feature_groups(region_name)
    X = df[X_cols].values
    print(f"  Features iniciales: {len(X_cols)}")
    print(f"  Nombres: {X_cols}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)

    mi = mutual_info_regression(X_scaled, y, random_state=42)
    mi_scores = pd.DataFrame({"feature": X_cols, "mi": mi}).sort_values("mi", ascending=False)
    print(f"\n  Top 10 MI scores:")
    for _, row in mi_scores.head(10).iterrows():
        print(f"    {row['feature']:25s} {row['mi']:.4f}")

    top_n = min(10, len(X_cols))
    X_top = X_scaled[:, mi_scores.head(top_n).index.values]

    print(f"\n  Walk-Forward Validation (expanding window):")
    n = len(y)
    test_size = 60
    train_sizes = np.arange(120, n - test_size, 24)
    wf_preds = np.full(n, np.nan)

    for train_end in train_sizes:
        train_idx = slice(0, train_end)
        test_idx = slice(train_end, train_end + 24)
        if test_idx.stop > n:
            test_idx = slice(train_end, n)
        X_tr, y_tr = X_top[train_idx], y[train_idx]
        X_te, y_te = X_top[test_idx], y[test_idx]
        if len(y_te) == 0:
            continue
        scaler_wf = StandardScaler()
        X_tr_s = scaler_wf.fit_transform(X_tr)
        X_te_s = scaler_wf.transform(X_te)
        m = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42, selection="random")
        m.fit(X_tr_s, y_tr)
        wf_preds[test_idx] = m.predict(X_te_s)

    valid = ~np.isnan(wf_preds)
    wf_r2 = r2_score(y[valid], wf_preds[valid])
    wf_rmse = np.sqrt(mean_squared_error(y[valid], wf_preds[valid]))
    print(f"  Walk-Forward R2: {wf_r2:.4f}, RMSE: {wf_rmse:.4f}")

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df.time.values, y, "b-", label="Observed", alpha=0.5, linewidth=0.6)
    ax.plot(df.time.values[valid], wf_preds[valid], "r-", label="Walk-Forward pred", alpha=0.7, linewidth=0.6)
    ax.axvline(x=df.time.values[train_sizes[0]], color="gray", linestyle="--", alpha=0.3)
    ax.set_xlabel("Time"); ax.set_ylabel(f"{region_name} anomaly")
    ax.set_title(f"{region_name}: Walk-Forward ElasticNet (R2={wf_r2:.3f})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    out = FIGURES_DIR / f"walkforward_{region_key}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  Figura: {out}")

    results.append({
        "region": region_name, "model": "ElasticNet_WF",
        "r2": wf_r2, "rmse": wf_rmse, "features": len(X_cols), "selected": top_n,
    })

print("\n" + "=" * 60)
print("2. ANALISIS ESTACIONAL (ENSO-CONDITIONED)")
print("=" * 60)

for region_name, target_col in TARGETS.items():
    print(f"\n--- {region_name} ---")
    region_key = region_name.lower()
    y = df[target_col].values
    X_cols = _get_feature_groups(region_name)
    X = df[X_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    mi = mutual_info_regression(X_scaled, y, random_state=42)
    top_n = min(10, len(X_cols))
    top_idx = np.argsort(mi)[-top_n:]
    X_top = X_scaled[:, top_idx]

    enso_cat = np.full(len(df), "Neutral")
    enso_cat[df["oni"].values > 1.0] = "El Nino"
    enso_cat[df["oni"].values < -1.0] = "La Nina"

    for season_name, season_months in SEASONS.items():
        season_mask = df["month"].isin(season_months)
        if season_mask.sum() < 30:
            continue
        mask = season_mask.values
        y_seas = y[mask]
        X_seas = X_top[mask]
        ens_cat_seas = enso_cat[mask]
        scaler_s = StandardScaler()
        X_seas_s = scaler_s.fit_transform(X_seas)
        split = int(len(y_seas) * 0.8)
        if split < 30 or len(y_seas) - split < 10:
            continue
        X_tr, X_te = X_seas_s[:split], X_seas_s[split:]
        y_tr, y_te = y_seas[:split], y_seas[split:]
        m = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42, selection="random")
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_te)
        r2 = r2_score(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        print(f"  {season_name:5s} (n={len(y_seas):3d}): R2={r2:.4f}, RMSE={rmse:.4f}")
        results.append({
            "region": region_name, "model": f"ElasticNet_{season_name}",
            "r2": r2, "rmse": rmse, "features": len(X_cols), "selected": top_n,
        })

        for ens_type in ["El Nino", "La Nina", "Neutral"]:
            ens_mask = (ens_cat_seas[split:] == ens_type)
            if ens_mask.sum() < 5:
                continue
            r2_e = r2_score(y_te[ens_mask], y_pred[ens_mask])
            rmse_e = np.sqrt(mean_squared_error(y_te[ens_mask], y_pred[ens_mask]))
            print(f"    {ens_type:10s}: n={ens_mask.sum():3d}, R2={r2_e:.4f}, RMSE={rmse_e:.4f}")

print("\n" + "=" * 60)
print("3. GAM (pyGAM)")
print("=" * 60)

try:
    from pygam import LinearGAM, s, te
    print("  pyGAM importado exitosamente")

    for region_name, target_col in TARGETS.items():
        print(f"\n--- {region_name} ---")
        region_key = region_name.lower()
        y = df[target_col].values
        X_cols = _get_feature_groups(region_name)
        X = df[X_cols].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)

        mi = mutual_info_regression(X_scaled, y, random_state=42)
        top_n = min(6, len(X_cols))
        top_idx = np.argsort(mi)[-top_n:]
        top_names = [X_cols[i] for i in top_idx]
        X_top = X_scaled[:, top_idx]
        print(f"  Top {top_n} features para GAM: {top_names}")

        gam = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4) + s(5)).fit(X_top[:400], y[:400])
        y_pred = gam.predict(X_top[400:])
        r2 = r2_score(y[400:], y_pred)
        rmse = np.sqrt(mean_squared_error(y[400:], y_pred))
        print(f"  GAM test (2014-2026): R2={r2:.4f}, RMSE={rmse:.4f}")
        results.append({
            "region": region_name, "model": "GAM",
            "r2": r2, "rmse": rmse, "features": len(X_cols), "selected": top_n,
        })

        fig, axes = plt.subplots(2, 3, figsize=(12, 6))
        axes = axes.ravel()
        for i in range(min(top_n, 6)):
            XX = gam.generate_X_grid(term=i)
            axes[i].plot(XX[:, i], gam.partial_dependence(term=i, X=XX), color="steelblue")
            axes[i].fill_between(XX[:, i], gam.partial_dependence(term=i, X=XX, width=0.95)[:, 0],
                                 gam.partial_dependence(term=i, X=XX, width=0.95)[:, 1],
                                 alpha=0.3, color="steelblue")
            axes[i].set_title(top_names[i], fontsize=8)
            axes[i].set_xlabel("")
            axes[i].tick_params(labelsize=7)
        plt.suptitle(f"GAM Partial Dependence - {region_name}", fontsize=12)
        plt.tight_layout()
        out = FIGURES_DIR / f"gam_pdp_{region_key}.png"
        plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
        print(f"  PDP: {out}")

except ImportError:
    print("  pyGAM no disponible, saltando GAM...")
except Exception as e:
    print(f"  Error en GAM: {e}")

print("\n" + "=" * 60)
print("4. COMPARACION CON MODELO BASE (OLS/Ridge/ElasticNet)")
print("=" * 60)

for region_name, target_col in TARGETS.items():
    print(f"\n--- {region_name} ---")
    region_key = region_name.lower()
    y = df[target_col].values
    X_cols = _get_feature_groups(region_name)
    X = df[X_cols].values

    split = 360
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    models = {
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42, selection="random"),
    }

    for mname, model in models.items():
        scaler_m = StandardScaler()
        X_tr_s = scaler_m.fit_transform(X_tr)
        X_te_s = scaler_m.transform(X_te)
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        r2 = r2_score(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        print(f"  {mname:15s}: R2={r2:.4f}, RMSE={rmse:.4f}")
        results.append({
            "region": region_name, "model": mname,
            "r2": r2, "rmse": rmse, "features": len(X_cols), "selected": len(X_cols),
        })

results_df = pd.DataFrame(results)
results_path = TABLES_DIR / "model_results_v3.csv"
results_df.to_csv(results_path, index=False)
print(f"\nResultados guardados: {results_path}")
print(results_df.to_string(index=False))

print("\n" + "=" * 60)
print("5. IMPORTANCIA DE FEATURES (Coeficientes ElasticNet)")
print("=" * 60)

for region_name, target_col in TARGETS.items():
    print(f"\n--- {region_name} ---")
    region_key = region_name.lower()
    y = df[target_col].values
    X_cols = _get_feature_groups(region_name)
    X = df[X_cols].values
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    m = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42, selection="random")
    m.fit(X_s, y)
    coefs = pd.DataFrame({"feature": X_cols, "coef": m.coef_}).sort_values("coef", key=abs, ascending=False)
    print(f"  Top 10 coeficientes:")
    for _, row in coefs.head(10).iterrows():
        print(f"    {row['feature']:25s} {row['coef']:.4f}")
    coefs.to_csv(TABLES_DIR / f"feature_importance_{region_key}.csv", index=False)

print(f"\nPROCESO COMPLETADO")

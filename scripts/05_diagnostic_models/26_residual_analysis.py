import sys, warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

RES_DIR = FIGURES_DIR / "residuals"
RES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("ANALISIS DE RESIDUALES")
print("Autocorrelacion, Heteroscedasticidad, Normalidad")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

targets = {"Andes": "Andes", "Orinoquia": "Orinoquia"}
oni_cols = ["oni", "oni_lag_1", "oni_lag_2", "oni_lag_3", "oni_lag_4", "oni_lag_5", "oni_lag_6"]
era5_vars = ["t2m", "d2m", "u10", "v10", "msl", "sp", "q"]

all_residuals = {}

for region_name, target_col in targets.items():
    print(f"\n{'='*60}")
    print(f"REGION: {region_name}")
    print(f"{'='*60}")

    region_lower = region_name.lower()
    era5_cols = [f"{v}_{region_lower}" for v in era5_vars]
    era5_cols += [f"{v}_{region_lower}_kgkg" for v in ["q"]]
    feature_cols = oni_cols + [c for c in era5_cols if c in df.columns]
    topo_cols = [c for c in df.columns if c.startswith(f"elev_{region_lower}_") or
                 c.startswith(f"slope_{region_lower}_")]
    feature_cols += [c for c in topo_cols if c in df.columns]
    feature_cols = list(dict.fromkeys(feature_cols))

    X = df[feature_cols].values
    y = df[target_col].values
    n = len(y)

    split = 360
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    models = {
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42, selection="random"),
    }

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(f"Diagnostico de Residuales — {region_name}", fontsize=14, fontweight="bold")

    for idx, (mname, model) in enumerate(models.items()):
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        residuals = y_te - y_pred

        all_residuals[f"{region_name}_{mname}"] = residuals

        print(f"\n  --- {mname} ---")
        print(f"  n_test={len(residuals)}, mean_resid={np.mean(residuals):.4f}, "
              f"std_resid={np.std(residuals):.4f}")

        ax = axes[0, idx]
        ax.scatter(y_pred, residuals, s=15, alpha=0.5, c="steelblue")
        ax.axhline(0, color="red", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Predicho"); ax.set_ylabel("Residual")
        ax.set_title(f"{mname}: Residuals vs Fitted")
        ax.grid(True, alpha=0.3)

        try:
            from statsmodels.stats.diagnostic import het_breuschpagan
            bp_test = het_breuschpagan(residuals, X_te_s)
            print(f"    Breusch-Pagan p={bp_test[1]:.4f}")
        except:
            print(f"    Breusch-Pagan: no disponible")

        ax = axes[1, idx]
        pd.plotting.autocorrelation_plot(residuals, ax=ax)
        ax.set_title(f"{mname}: ACF de Residuales")
        ax.set_xlabel("Lag (meses)")
        ax.axhline(0, color="gray", linewidth=0.5)

        from statsmodels.stats.diagnostic import acorr_ljungbox
        lb = acorr_ljungbox(residuals, lags=[12], return_df=False)
        lb_p = lb['lb_pvalue'].iloc[0] if hasattr(lb, 'iloc') else lb.lb_pvalue[0]
        lb_stat = lb['lb_stat'].iloc[0] if hasattr(lb, 'iloc') else lb.lb_stat[0]
        print(f"    Ljung-Box Q(12): stat={lb_stat:.2f}, p={lb_p:.4f}")

        ax = axes[2, idx]
        from scipy.stats import probplot
        probplot(residuals, dist="norm", plot=ax)
        ax.set_title(f"{mname}: Q-Q Plot")
        ax.grid(True, alpha=0.3)

        from scipy.stats import shapiro, jarque_bera
        sw_s, sw_p = shapiro(residuals[np.isfinite(residuals)][:5000])
        jb_s, jb_p = jarque_bera(residuals[np.isfinite(residuals)])
        print(f"    Shapiro-Wilk p={sw_p:.4f}")
        print(f"    Jarque-Bera p={jb_p:.4f} (stat={jb_s:.2f})")

    plt.tight_layout()
    out = RES_DIR / f"residual_diagnostics_{region_lower}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  Diagnostico: {out}")

print("\n" + "=" * 60)
print("TABLA RESUMEN DE DIAGNOSTICO")
print("=" * 60)

summary_rows = []
for name, residuals in all_residuals.items():
    from scipy.stats import shapiro, jarque_bera
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(residuals, lags=[12], return_df=False)
    lb_p = lb['lb_pvalue'].iloc[0] if hasattr(lb, 'iloc') else lb.lb_pvalue[0]
    summary_rows.append({
        "model": name,
        "mean_resid": f"{np.mean(residuals):.4f}",
        "std_resid": f"{np.std(residuals):.4f}",
        "shapiro_p": f"{sw_p:.4f}",
        "jarque_bera_p": f"{jb_p:.4f}",
        "ljungbox_p": f"{lb_p:.4f}",
        "normal?" if sw_p > 0.05 else "hetero?": "",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
out_csv = TABLES_DIR / "residual_diagnostics.csv"
summary_df.to_csv(out_csv, index=False)
print(f"\nTabla: {out_csv}")

print("\nPROCESO COMPLETADO")

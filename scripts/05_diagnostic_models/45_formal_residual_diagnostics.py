import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, TABLES_DIR

warnings.filterwarnings("ignore")
ADV = TABLES_DIR / "advanced"
ADV.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("45: FORMAL RESIDUAL DIAGNOSTICS")
print("Ljung-Box, Breusch-Pagan, Ramsey RESET, Jarque-Bera, Durbin-Watson")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
print(f"Dataset: {df.shape[0]} meses")

oni_cols = ["oni", "oni_lag_1", "oni_lag_2", "oni_lag_3", "oni_lag_4",
            "oni_lag_5", "oni_lag_6"]
multi_cols = oni_cols + ["mei", "mei_lag_1", "mei_lag_2",
                          "amo", "amo_lag_1", "amo_lag_2",
                          "soi", "soi_lag_1", "nino4", "nino4_lag_1"]
oni_cols = [c for c in oni_cols if c in df.columns]
multi_cols = [c for c in multi_cols if c in df.columns]

def durbin_watson(residuals):
    diff = np.diff(residuals)
    num = np.sum(diff ** 2)
    den = np.sum(residuals ** 2)
    return num / den if den > 0 else 2.0

def breusch_pagan(residuals, X):
    n = len(residuals)
    e2 = residuals ** 2
    Xd = np.column_stack([np.ones(n), X])
    try:
        beta = np.linalg.lstsq(Xd, e2, rcond=None)[0]
        pred = Xd @ beta
        ssr = np.sum((e2 - pred) ** 2)
        sst = np.sum((e2 - np.mean(e2)) ** 2)
        r2_aux = 1 - ssr / sst if sst > 0 else 0
        lm = n * r2_aux
        p = 1 - stats.chi2.cdf(lm, X.shape[1])
        return lm, p
    except Exception:
        return np.nan, np.nan

def ramsey_reset(y, X, residuals, degree=2):
    n = len(y)
    y_pred = y - residuals
    X_ext = np.column_stack([np.ones(n), X])
    for d in range(2, degree + 1):
        X_ext = np.column_stack([X_ext, y_pred ** d])
    try:
        beta = np.linalg.lstsq(X_ext, y, rcond=None)[0]
        pred_ext = X_ext @ beta
        ssr_full = np.sum((y - pred_ext) ** 2)
        ssr_restr = np.sum(residuals ** 2)
        k = X.shape[1]
        f = ((ssr_restr - ssr_full) / (degree - 1)) / (ssr_full / (n - k - degree))
        p = 1 - stats.f.cdf(f, degree - 1, n - k - degree)
        return f, p
    except Exception:
        return np.nan, np.nan

results = []
n_test = df[df["time"] >= "2011-01-01"].shape[0]

for region in ["Andes", "Orinoquia"]:
    for name, cols in [("ONI-only", oni_cols), ("Multi-index", multi_cols)]:
        y_all = df[region].values
        X = df[cols].values
        valid = ~(np.isnan(y_all) | np.isnan(X).any(axis=1))
        y, X = y_all[valid], X[valid]
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        train_idx = slice(0, len(y) - n_test)
        test_idx = slice(len(y) - n_test, len(y))
        m = ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42).fit(Xs[train_idx], y[train_idx])
        residuals = y[test_idx] - m.predict(Xs[test_idx])

        n_resid = len(residuals)
        if n_resid < 10:
            continue

        # Ljung-Box
        acf = np.correlate(residuals, residuals, mode="full")[n_resid - 1:]
        acf = acf / acf[0]
        q_stat = n_resid * (n_resid + 2) * np.sum(acf[1:13] ** 2 / (n_resid - np.arange(1, 13)))
        p_lb = 1 - stats.chi2.cdf(q_stat, 12)

        # Durbin-Watson
        dw = durbin_watson(residuals)

        # Breusch-Pagan
        lm_bp, p_bp = breusch_pagan(residuals, Xs[test_idx])

        # Jarque-Bera
        jb = (n_resid / 6) * (stats.skew(residuals) ** 2 + (stats.kurtosis(residuals, fisher=True) ** 2) / 4)
        p_jb = 1 - stats.chi2.cdf(jb, 2)

        # Ramsey RESET
        f_reset, p_reset = ramsey_reset(y[test_idx], Xs[test_idx], residuals)

        # Significant flags
        results.append({
            "region": region, "predictor_set": name,
            "n_residuals": n_resid,
            "ljung_box_Q": round(q_stat, 2),
            "ljung_box_p": round(p_lb, 4),
            "ljung_box_significant_005": p_lb < 0.05,
            "durbin_watson": round(dw, 4),
            "dw_autocorrelation": abs(dw - 2) > 0.5,
            "breusch_pagan_LM": round(lm_bp, 2),
            "breusch_pagan_p": round(p_bp, 4),
            "bp_heteroscedastic": p_bp < 0.05,
            "jarque_bera": round(jb, 2),
            "jarque_bera_p": round(p_jb, 4),
            "jb_non_normal": p_jb < 0.05,
            "ramsey_reset_F": round(f_reset, 4),
            "ramsey_reset_p": round(p_reset, 4),
            "reset_misspecification": p_reset < 0.05
        })
        print(f"\n{region} {name}:")
        print(f"  Ljung-Box Q={q_stat:.1f} (p={p_lb:.4f})")
        print(f"  Durbin-Watson={dw:.3f}")
        print(f"  Breusch-Pagan LM={lm_bp:.1f} (p={p_bp:.4f})")
        print(f"  Jarque-Bera={jb:.1f} (p={p_jb:.4f})")
        print(f"  Ramsey RESET F={f_reset:.3f} (p={p_reset:.4f})")

rdf = pd.DataFrame(results)
rdf.to_csv(ADV / "residual_formal_diagnostics.csv", index=False)
print(f"\nGuardado: residual_formal_diagnostics.csv")

# Per-test pass/fail summary
for test_name in ["ljung_box", "durbin_watson", "breusch_pagan", "jarque_bera", "ramsey_reset"]:
    passed = sum(1 for _, r in rdf.iterrows() if not r.get(f"{test_name}_significant_005" if test_name != "durbin_watson" else "dw_autocorrelation", True))
    total = len(rdf)
    print(f"  {test_name}: {passed}/{total} pass")

print("COMPLETADO 45")

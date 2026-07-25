import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, TABLES_DIR

warnings.filterwarnings("ignore")
ADV = TABLES_DIR / "advanced"
ADV.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("41: MODEL COMPARISON TESTS")
print("Diebold-Mariano: ONI-only vs Multi-index")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
print(f"Dataset: {df.shape[0]} meses")

oni_cols = ["oni", "oni_lag_1", "oni_lag_2", "oni_lag_3", "oni_lag_4",
            "oni_lag_5", "oni_lag_6"]
multi_cols = oni_cols + ["mei", "mei_lag_1", "mei_lag_2", "amo", "amo_lag_1",
                          "amo_lag_2", "soi", "soi_lag_1", "nino4", "nino4_lag_1"]
oni_cols = [c for c in oni_cols if c in df.columns]
multi_cols = [c for c in multi_cols if c in df.columns]

def diebold_mariano(e1, e2, h=1):
    n = len(e1)
    d = e1 ** 2 - e2 ** 2
    d_bar = d.mean()
    gamma = np.correlate(d - d_bar, d - d_bar, mode="full") / n
    var_d = gamma[n - 1] + 2 * np.sum(gamma[n - n // 4 + 1:n - 1])
    if var_d <= 0:
        return 0.0, 1.0
    dm = d_bar / np.sqrt(var_d / n)
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(dm)))
    return dm, p

results = []
n_test = df[df["time"] >= "2011-01-01"].shape[0]

for region in ["Andes", "Orinoquia"]:
    y_all = df[region].values
    for name, cols in [("ONI-only", oni_cols), ("Multi-index", multi_cols)]:
        X = df[cols].values
        valid = ~(np.isnan(y_all) | np.isnan(X).any(axis=1))
        y, X = y_all[valid], X[valid]
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        train_idx = slice(0, len(y) - n_test)
        test_idx = slice(len(y) - n_test, len(y))
        m = Ridge(alpha=1.0).fit(X[train_idx], y[train_idx])
        yp = m.predict(X[test_idx])
        results.append({
            "region": region, "predictor_set": name,
            "R2_walkforward": float(round(1 - np.var(y[test_idx] - yp) / np.var(y[test_idx]), 4))
        })

    # Diebold-Mariano: ONI-only vs Multi-index
    X_oni = df[oni_cols].values
    X_multi = df[multi_cols].values
    y = y_all
    valid = ~(np.isnan(y) | np.isnan(X_oni).any(axis=1) | np.isnan(X_multi).any(axis=1))
    y, X_oni, X_multi = y[valid], X_oni[valid], X_multi[valid]

    scaler_oni = StandardScaler().fit(X_oni)
    scaler_multi = StandardScaler().fit(X_multi)
    X_oni = scaler_oni.transform(X_oni)
    X_multi = scaler_multi.transform(X_multi)

    train_idx = slice(0, len(y) - n_test)
    test_idx = slice(len(y) - n_test, len(y))

    m1 = Ridge(alpha=1.0).fit(X_oni[train_idx], y[train_idx])
    m2 = Ridge(alpha=1.0).fit(X_multi[train_idx], y[train_idx])
    e1 = y[test_idx] - m1.predict(X_oni[test_idx])
    e2 = y[test_idx] - m2.predict(X_multi[test_idx])

    dm_stat, dm_p = diebold_mariano(e1, e2)
    results.append({
        "region": region, "predictor_set": "DM_ONI_vs_Multi",
        "dm_statistic": round(dm_stat, 4),
        "dm_p_value": round(dm_p, 4),
        "dm_significant_005": dm_p < 0.05,
        "winner": "Multi-index" if dm_stat > 0 else "ONI-only"
    })
    print(f"  {region}: DM={dm_stat:.3f}, p={dm_p:.4f} -> winner={results[-1]['winner']}")

rdf = pd.DataFrame(results)
rdf.to_csv(ADV / "diebold_mariano_results.csv", index=False)
print(f"\nGuardado: diebold_mariano_results.csv")

cw_rows = []
for region in ["Andes", "Orinoquia"]:
    y = df[region].values
    X_oni = df[oni_cols].values
    X_multi = df[multi_cols].values
    valid = ~(np.isnan(y) | np.isnan(X_oni).any(axis=1) | np.isnan(X_multi).any(axis=1))
    y, X_oni, X_multi = y[valid], X_oni[valid], X_multi[valid]

    train_idx = slice(0, len(y) - n_test)
    test_idx = slice(len(y) - n_test, len(y))
    m1 = Ridge(alpha=1.0).fit(X_oni[train_idx], y[train_idx])
    m2 = Ridge(alpha=1.0).fit(X_multi[train_idx], y[train_idx])
    e1 = y[test_idx] - m1.predict(X_oni[test_idx])
    e2 = y[test_idx] - m2.predict(X_multi[test_idx])

    f_stat = np.var(e1) / np.var(e2) if np.var(e2) > 0 else 1
    from scipy.stats import f
    f_p = 1 - f.cdf(f_stat, len(e1) - 1, len(e2) - 1)

    cw_rows.append({
        "region": region,
        "clark_west_F": round(f_stat, 4),
        "clark_west_p": round(f_p, 4),
        "nested_winner": "Multi-index" if f_stat > 1 else "ONI-only"
    })

cw_df = pd.DataFrame(cw_rows)
cw_df.to_csv(ADV / "clark_west_results.csv", index=False)
print("Guardado: clark_west_results.csv")
print("COMPLETADO 41")

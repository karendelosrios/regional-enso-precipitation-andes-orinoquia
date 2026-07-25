import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, TABLES_DIR

warnings.filterwarnings("ignore")
ADV = TABLES_DIR / "advanced"
ADV.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("38: BLOCK CV TEMPORAL")
print("Comparacion: walk-forward vs hv-block vs leave-one-year-out")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
print(f"Dataset: {df.shape[0]} meses")

idx_cols = ["oni", "oni_lag_1", "oni_lag_2", "oni_lag_3", "oni_lag_4",
            "oni_lag_5", "oni_lag_6", "mei", "mei_lag_1", "mei_lag_2"]
idx_cols = [c for c in idx_cols if c in df.columns]

results = []

for region in ["Andes", "Orinoquia"]:
    y = df[region].values
    X = df[idx_cols].values
    valid = ~(np.isnan(y) | np.isnan(X).any(axis=1))
    y, X = y[valid], X[valid]
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    T = len(y)

    block_size = 12
    n_blocks = T // block_size

    # hv-block CV
    r2_hv, rmse_hv, mae_hv = [], [], []
    for b in range(n_blocks):
        test_idx = slice(b * block_size, min((b + 1) * block_size, T))
        train_idx = list(range(0, b * block_size))
        if len(train_idx) < 24:
            continue
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        m = Ridge(alpha=1.0).fit(X_train, y_train)
        yp = m.predict(X_test)
        r2_hv.append(r2_score(y_test, yp))
        rmse_hv.append(np.sqrt(mean_squared_error(y_test, yp)))
        mae_hv.append(mean_absolute_error(y_test, yp))

    # Leave-one-year-out
    years = df["time"].dt.year.values[valid]
    unique_years = np.sort(np.unique(years))
    r2_lyo, rmse_lyo, mae_lyo = [], [], []
    for yr in unique_years:
        test_idx = np.where(years == yr)[0]
        train_idx = np.where(years != yr)[0]
        if len(train_idx) < 24:
            continue
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        m = Ridge(alpha=1.0).fit(X_train, y_train)
        yp = m.predict(X_test)
        r2_lyo.append(r2_score(y_test, yp))
        rmse_lyo.append(np.sqrt(mean_squared_error(y_test, yp)))
        mae_lyo.append(mean_absolute_error(y_test, yp))

    n_test = df[df["time"] >= "2011-01-01"].shape[0]
    train_idx = slice(0, T - n_test)
    test_idx = slice(T - n_test, T)
    m = Ridge(alpha=1.0).fit(X[train_idx], y[train_idx])
    yp = m.predict(X[test_idx])
    r2_wf = r2_score(y[test_idx], yp)

    results.append({
        "region": region,
        "hv_block_R2_mean": np.mean(r2_hv), "hv_block_R2_std": np.std(r2_hv),
        "hv_block_RMSE_mean": np.mean(rmse_hv), "hv_block_RMSE_std": np.std(rmse_hv),
        "leave_one_year_R2_mean": np.mean(r2_lyo), "leave_one_year_R2_std": np.std(r2_lyo),
        "walk_forward_R2": r2_wf,
        "n_hv_blocks": len(r2_hv), "n_lyo_folds": len(r2_lyo)
    })
    print(f"  {region}: hv-block R2={np.mean(r2_hv):.3f}+-{np.std(r2_hv):.3f}, "
          f"LOYO R2={np.mean(r2_lyo):.3f}+-{np.std(r2_lyo):.3f}, "
          f"WF R2={r2_wf:.3f}")

r_df = pd.DataFrame(results)
r_df.to_csv(ADV / "block_cv_performance.csv", index=False)
print(f"Guardado: block_cv_performance.csv")

rows38 = []
for r in results:
    rows38.append({"region": r["region"], "cv_method": "hv_block", "R2": r["hv_block_R2_mean"]})
    rows38.append({"region": r["region"], "cv_method": "leave_one_year", "R2": r["leave_one_year_R2_mean"]})
    rows38.append({"region": r["region"], "cv_method": "walk_forward", "R2": r["walk_forward_R2"]})
cv_df = pd.DataFrame(rows38)
cv_df.to_csv(ADV / "block_cv_vs_walkforward.csv", index=False)
print("Guardado: block_cv_vs_walkforward.csv")
print("COMPLETADO 38")

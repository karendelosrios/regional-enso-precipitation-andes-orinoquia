"""Nested temporal validation for Article 1 regional models."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

try:
    from pygam import LinearGAM, s
except Exception:
    LinearGAM = None
    s = None

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

REGIONS = ["Andes", "Orinoquia"]
SPLIT_DATE = pd.Timestamp("2011-01-01")
TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV.mkdir(parents=True, exist_ok=True)
FIG_ADV.mkdir(parents=True, exist_ok=True)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) < 3:
        corr = np.nan
        spear = np.nan
    else:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else np.nan
        spear = float(stats.spearmanr(y_true, y_pred).correlation) if np.std(y_pred) > 0 else np.nan
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "Pearson_obs_pred": corr,
        "Spearman_obs_pred": spear,
    }


def feature_columns(df: pd.DataFrame, region: str, set_name: str) -> list[str]:
    region_key = region.lower()
    oni = ["oni"] + [f"oni_lag_{i}" for i in range(1, 7)]
    era5_prefixes = ["t2m", "d2m", "u10", "v10", "msl", "sp", "q"]
    era5 = [c for c in df.columns if any(c == f"{p}_{region_key}" or c == f"{p}_{region_key}_kgkg" for p in era5_prefixes)]
    indices = []
    for base in ["pdo", "amo", "mei", "soi", "nino12", "nino3", "nino34", "nino4"]:
        indices += [base] + [f"{base}_lag_{i}" for i in range(1, 7)]
    if set_name == "oni_only":
        cols = oni
    elif set_name == "oni_era5":
        cols = oni + era5
    else:
        cols = oni + era5 + indices
    return [c for c in dict.fromkeys(cols) if c in df.columns and c not in REGIONS]


def model_grid(model_name: str):
    if model_name == "LinearRegression":
        return Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", LinearRegression())]), {}
    if model_name == "Ridge":
        return Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", Ridge())]), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
    if model_name == "ElasticNet":
        return Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", ElasticNet(max_iter=20000, random_state=42))]), {
            "model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0],
            "model__l1_ratio": [0.2, 0.5, 0.8],
        }
    if model_name == "RandomForest":
        return Pipeline([("imputer", SimpleImputer()), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))]), {
            "model__n_estimators": [200],
            "model__max_depth": [3, 5, None],
            "model__min_samples_leaf": [5, 10],
        }
    if model_name == "XGBoost" and XGBRegressor is not None:
        return Pipeline([("imputer", SimpleImputer()), ("model", XGBRegressor(random_state=42, verbosity=0, n_jobs=1))]), {
            "model__n_estimators": [100, 200],
            "model__max_depth": [2, 3],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
        }
    return None, None


def fit_predict_gam(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray | None:
    if LinearGAM is None or s is None:
        return None
    k = min(5, X_train.shape[1])
    if k < 1:
        return None
    imp = SimpleImputer()
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(imp.fit_transform(X_train))[:, :k]
    Xte = scaler.transform(imp.transform(X_test))[:, :k]
    terms = s(0)
    for i in range(1, k):
        terms += s(i)
    gam = LinearGAM(terms).fit(Xtr, y_train)
    return np.asarray(gam.predict(Xte), dtype=float)


def nested_expanding_predictions(X: np.ndarray, y: np.ndarray, model_name: str, min_train: int = 180, step: int = 12) -> tuple[np.ndarray, np.ndarray]:
    preds = np.full(len(y), np.nan)
    for train_end in range(min_train, len(y) - 1, step):
        test_end = min(train_end + step, len(y))
        X_train, y_train = X[:train_end], y[:train_end]
        X_test = X[train_end:test_end]
        if model_name == "ZeroBaseline":
            preds[train_end:test_end] = 0.0
            continue
        if model_name == "GAM":
            yhat = fit_predict_gam(X_train, y_train, X_test)
            if yhat is not None:
                preds[train_end:test_end] = yhat
            continue
        model, grid = model_grid(model_name)
        if model is None:
            continue
        splits = min(4, max(2, len(y_train) // 60))
        cv = TimeSeriesSplit(n_splits=splits)
        search = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        search.fit(X_train, y_train)
        preds[train_end:test_end] = search.predict(X_test)
    valid = ~np.isnan(preds)
    return y[valid], preds[valid]


def fixed_holdout(df: pd.DataFrame, region: str, feature_set: str, model_name: str) -> dict[str, float | str | int]:
    cols = feature_columns(df, region, feature_set)
    train = df[df["time"] < SPLIT_DATE].dropna(subset=[region])
    test = df[df["time"] >= SPLIT_DATE].dropna(subset=[region])
    X_train, y_train = train[cols].to_numpy(float), train[region].to_numpy(float)
    X_test, y_test = test[cols].to_numpy(float), test[region].to_numpy(float)
    if model_name == "ZeroBaseline":
        y_pred = np.zeros_like(y_test)
    elif model_name == "GAM":
        y_pred = fit_predict_gam(X_train, y_train, X_test)
        if y_pred is None:
            raise RuntimeError("GAM unavailable")
    else:
        model, grid = model_grid(model_name)
        if model is None:
            raise RuntimeError(f"{model_name} unavailable")
        cv = TimeSeriesSplit(n_splits=5)
        search = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        search.fit(X_train, y_train)
        y_pred = search.predict(X_test)
    out = metrics(y_test, y_pred)
    out.update({"region": region, "feature_set": feature_set, "model": model_name, "validation": "fixed_1981_2010_to_2011_2026", "n_train": len(y_train), "n_test": len(y_test), "n_features": len(cols)})
    return out


def extreme_metrics(region: str, feature_set: str, model: str, y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float | str | int]]:
    rows = []
    q_low, q_high = np.quantile(y_true, [0.1, 0.9])
    for name, mask in [("dry_p10", y_true <= q_low), ("wet_p90", y_true >= q_high)]:
        if mask.sum() < 5:
            continue
        row = metrics(y_true[mask], y_pred[mask])
        row.update({"region": region, "feature_set": feature_set, "model": model, "event_class": name, "n": int(mask.sum())})
        rows.append(row)
    return rows


def main() -> None:
    df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    feature_sets = ["oni_only", "oni_era5", "multi_index"]
    model_names = ["ZeroBaseline", "LinearRegression", "Ridge", "ElasticNet", "GAM", "RandomForest", "XGBoost"]
    if XGBRegressor is None:
        model_names.remove("XGBoost")
    if LinearGAM is None:
        model_names.remove("GAM")

    fixed_rows = []
    rolling_rows = []
    extreme_rows = []

    for region in REGIONS:
        for feature_set in feature_sets:
            cols = feature_columns(df, region, feature_set)
            if not cols:
                continue
            X = df[cols].to_numpy(float)
            y = df[region].to_numpy(float)
            for model_name in model_names:
                try:
                    fixed_rows.append(fixed_holdout(df, region, feature_set, model_name))
                    y_roll, p_roll = nested_expanding_predictions(X, y, model_name)
                    if len(y_roll) >= 24:
                        row = metrics(y_roll, p_roll)
                        row.update({"region": region, "feature_set": feature_set, "model": model_name, "validation": "nested_expanding_window", "n_test": len(y_roll), "n_features": len(cols)})
                        rolling_rows.append(row)
                        extreme_rows.extend(extreme_metrics(region, feature_set, model_name, y_roll, p_roll))
                    print(f"{region} {feature_set} {model_name}: OK")
                except Exception as exc:
                    print(f"{region} {feature_set} {model_name}: skipped ({exc})")

    fixed_df = pd.DataFrame(fixed_rows)
    rolling_df = pd.DataFrame(rolling_rows)
    extreme_df = pd.DataFrame(extreme_rows)
    fixed_df.to_csv(TAB_ADV / "nested_temporal_model_performance.csv", index=False)
    rolling_df.to_csv(TAB_ADV / "rolling_window_model_performance.csv", index=False)
    extreme_df.to_csv(TAB_ADV / "extreme_event_model_metrics.csv", index=False)

    if not rolling_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot = rolling_df[rolling_df["feature_set"].isin(["oni_only", "multi_index"])]
        labels = []
        vals = []
        colors = []
        for _, row in plot.iterrows():
            labels.append(f"{row['region']}\n{row['feature_set']}\n{row['model']}")
            vals.append(row["R2"])
            colors.append("#2E86AB" if row["region"] == "Andes" else "#A23B72")
        ax.bar(range(len(vals)), vals, color=colors, alpha=0.85)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
        ax.set_ylabel("R2")
        ax.set_title("Nested expanding-window model skill")
        fig.tight_layout()
        fig.savefig(FIG_ADV / "nested_temporal_skill_summary.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("=" * 72)
    print("NESTED TEMPORAL VALIDATION COMPLETE")
    print("=" * 72)
    print(f"Fixed rows: {len(fixed_df)}")
    print(f"Rolling rows: {len(rolling_df)}")
    print(f"Extreme rows: {len(extreme_df)}")


if __name__ == "__main__":
    main()

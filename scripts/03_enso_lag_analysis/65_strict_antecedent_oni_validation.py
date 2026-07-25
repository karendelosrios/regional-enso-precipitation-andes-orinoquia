"""Fixed-split validation for strictly antecedent ONI predictors.

This focused audit reproduces the preprocessing used by the article's temporal
validation while excluding current-month ONI. It reports ONI lags 1--6 only,
with hyperparameters selected inside the 1981--2010 training period.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, TABLES_DIR


SPLIT_DATE = pd.Timestamp("2011-01-01")
FEATURES = [f"oni_lag_{lag}" for lag in range(1, 7)]
MODEL_BY_REGION = {"Andes": "ElasticNet", "Orinoquia": "LinearRegression"}


def build_model(name: str):
    if name == "ElasticNet":
        model = Pipeline(
            [
                ("imputer", SimpleImputer()),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(max_iter=20000, random_state=42)),
            ]
        )
        grid = {
            "model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0],
            "model__l1_ratio": [0.2, 0.5, 0.8],
        }
    else:
        model = Pipeline(
            [
                ("imputer", SimpleImputer()),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        )
        grid = {}
    return model, grid


def main() -> None:
    df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    rows = []

    for region, model_name in MODEL_BY_REGION.items():
        train = df[df["time"] < SPLIT_DATE].dropna(subset=[region])
        test = df[df["time"] >= SPLIT_DATE].dropna(subset=[region])
        X_train = train[FEATURES].to_numpy(float)
        y_train = train[region].to_numpy(float)
        X_test = test[FEATURES].to_numpy(float)
        y_test = test[region].to_numpy(float)

        model, grid = build_model(model_name)
        search = GridSearchCV(
            model,
            grid,
            cv=TimeSeriesSplit(n_splits=5),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        pearson = float(np.corrcoef(y_test, pred)[0, 1]) if np.std(pred) > 0 else np.nan
        spearman = float(pd.Series(y_test).corr(pd.Series(pred), method="spearman"))
        rows.append(
            {
                "region": region,
                "predictor_set": "strict_oni_lags_1_6",
                "selected_model": model_name,
                "R2": round(float(r2_score(y_test, pred)), 3),
                "RMSE": round(float(np.sqrt(np.mean((y_test - pred) ** 2))), 3),
                "MAE": round(float(mean_absolute_error(y_test, pred)), 3),
                "Pearson": round(pearson, 3),
                "Spearman": round(spearman, 3),
                "n_features": len(FEATURES),
                "n_train": len(y_train),
                "n_test": len(y_test),
                "feature_names": ";".join(FEATURES),
                "best_params": str(search.best_params_),
            }
        )

    out = pd.DataFrame(rows)
    path = TABLES_DIR / "table4b_strict_antecedent_oni_validation.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()

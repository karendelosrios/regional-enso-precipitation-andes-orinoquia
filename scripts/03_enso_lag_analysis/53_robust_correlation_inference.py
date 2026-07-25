"""Robust ENSO-lag correlation inference for Article 1.

The key reviewer-facing safeguards are:
- effective sample size for autocorrelated monthly series,
- block bootstrap confidence intervals,
- circular-shift max-|r| tests for selecting the best lag,
- FDR correction within explicit hypothesis families.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

RNG = np.random.default_rng(42)
REGIONS = ["Andes", "Orinoquia"]
SEASONS = {"annual": list(range(1, 13)), "DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
MAX_LAG = 6
N_BOOT = 1000
N_PERM = 1000
BLOCK = 12

TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV.mkdir(parents=True, exist_ok=True)
FIG_ADV.mkdir(parents=True, exist_ok=True)


def season_name(month: int) -> str:
    if month in [12, 1, 2]:
        return "DJF"
    if month in [3, 4, 5]:
        return "MAM"
    if month in [6, 7, 8]:
        return "JJA"
    return "SON"


def lag_columns(df: pd.DataFrame, base: str) -> list[str]:
    cols = [base] if base in df.columns else []
    cols += [f"{base}_lag_{lag}" for lag in range(1, MAX_LAG + 1) if f"{base}_lag_{lag}" in df.columns]
    return cols


def lag_number(col: str, base: str) -> int:
    if col == base:
        return 0
    return int(col.rsplit("_", 1)[-1])


def clean_xy(df: pd.DataFrame, x_col: str, y_col: str) -> tuple[np.ndarray, np.ndarray]:
    sub = df[[x_col, y_col]].dropna()
    return sub[x_col].to_numpy(float), sub[y_col].to_numpy(float)


def ar1(x: np.ndarray) -> float:
    if len(x) < 3 or np.nanstd(x) == 0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def effective_n(x: np.ndarray, y: np.ndarray) -> float:
    r1x = np.clip(ar1(x), -0.99, 0.99)
    r1y = np.clip(ar1(y), -0.99, 0.99)
    neff = len(x) * (1 - r1x * r1y) / (1 + r1x * r1y)
    return float(np.clip(neff, 3, len(x)))


def p_from_r_eff(r: float, neff: float) -> float:
    if not np.isfinite(r) or neff <= 3 or abs(r) >= 1:
        return np.nan
    t = r * np.sqrt((neff - 2) / max(1e-12, 1 - r * r))
    return float(2 * stats.t.sf(abs(t), df=neff - 2))


def block_boot_ci(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> tuple[float, float]:
    n = len(x)
    vals = []
    starts = np.arange(max(1, n - BLOCK + 1))
    for _ in range(N_BOOT):
        idx = []
        while len(idx) < n:
            start = int(RNG.choice(starts))
            idx.extend(range(start, min(start + BLOCK, n)))
        idx = np.array(idx[:n])
        xb, yb = x[idx], y[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            continue
        r = stats.spearmanr(xb, yb).correlation if method == "spearman" else np.corrcoef(xb, yb)[0, 1]
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return np.nan, np.nan
    return tuple(np.percentile(vals, [2.5, 97.5]).astype(float))


def max_lag_permutation(df: pd.DataFrame, target: str, cols: list[str]) -> tuple[str, float, float]:
    observed = {}
    series = df[[target] + cols].dropna()
    y = series[target].to_numpy(float)
    for col in cols:
        x = series[col].to_numpy(float)
        if len(x) > 10 and np.std(x) > 0 and np.std(y) > 0:
            observed[col] = float(np.corrcoef(x, y)[0, 1])
    if not observed:
        return "", np.nan, np.nan
    best_col = max(observed, key=lambda c: abs(observed[c]))
    best_abs = abs(observed[best_col])
    null = []
    for _ in range(N_PERM):
        shift = int(RNG.integers(BLOCK, max(BLOCK + 1, len(y) - BLOCK)))
        vals = []
        for col in cols:
            x = np.roll(series[col].to_numpy(float), shift)
            if np.std(x) > 0 and np.std(y) > 0:
                vals.append(abs(np.corrcoef(x, y)[0, 1]))
        if vals:
            null.append(max(vals))
    p = (1 + np.sum(np.array(null) >= best_abs)) / (len(null) + 1)
    return best_col, observed[best_col], float(p)


def fdr_bh(pvals: pd.Series) -> pd.Series:
    p = pvals.to_numpy(float)
    q = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return pd.Series(q, index=pvals.index)
    order = np.argsort(p[valid])
    pv = p[valid][order]
    m = len(pv)
    qv = pv * m / np.arange(1, m + 1)
    qv = np.minimum.accumulate(qv[::-1])[::-1]
    valid_idx = np.where(valid)[0][order]
    q[valid_idx] = np.clip(qv, 0, 1)
    return pd.Series(q, index=pvals.index)


def main() -> None:
    df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df["month"] = df["time"].dt.month
    df["season"] = df["month"].map(season_name)

    index_bases = ["oni"]
    if "nino34" in df.columns:
        index_bases.append("nino34")

    records = []
    max_records = []
    family_records = []

    for base in index_bases:
        cols = lag_columns(df, base)
        if not cols:
            continue
        for region in REGIONS:
            for season, months in SEASONS.items():
                sdf = df if season == "annual" else df[df["month"].isin(months)]
                family = f"{base}_{'annual' if season == 'annual' else 'seasonal'}"
                best_col, best_r, max_p = max_lag_permutation(sdf, region, cols)
                max_records.append(
                    {
                        "index": base,
                        "region": region,
                        "season": season,
                        "best_lag_col": best_col,
                        "best_lag": lag_number(best_col, base) if best_col else np.nan,
                        "best_r": best_r,
                        "p_max_abs_lag": max_p,
                        "n_lags_tested": len(cols),
                        "hypothesis_family": family,
                    }
                )
                family_records.append(
                    {
                        "hypothesis_family": family,
                        "definition": "region x season x lag" if season != "annual" else "region x lag",
                        "index": base,
                    }
                )
                for col in cols:
                    x, y = clean_xy(sdf, col, region)
                    if len(x) < 30:
                        continue
                    pearson = float(np.corrcoef(x, y)[0, 1])
                    spearman = float(stats.spearmanr(x, y).correlation)
                    neff = effective_n(x, y)
                    p_eff = p_from_r_eff(pearson, neff)
                    ci_lo, ci_hi = block_boot_ci(x, y, method="pearson")
                    s_lo, s_hi = block_boot_ci(x, y, method="spearman")
                    records.append(
                        {
                            "index": base,
                            "region": region,
                            "season": season,
                            "lag_col": col,
                            "lag": lag_number(col, base),
                            "n": len(x),
                            "n_eff": neff,
                            "pearson_r": pearson,
                            "pearson_p_eff": p_eff,
                            "pearson_ci95_low": ci_lo,
                            "pearson_ci95_high": ci_hi,
                            "spearman_r": spearman,
                            "spearman_ci95_low": s_lo,
                            "spearman_ci95_high": s_hi,
                            "hypothesis_family": family,
                        }
                    )

    corr = pd.DataFrame(records)
    if not corr.empty:
        corr["pearson_q_fdr"] = corr.groupby("hypothesis_family", group_keys=False)["pearson_p_eff"].apply(fdr_bh)
    max_df = pd.DataFrame(max_records)
    families = pd.DataFrame(family_records).drop_duplicates()

    corr.to_csv(TAB_ADV / "robust_lag_correlations.csv", index=False)
    max_df.to_csv(TAB_ADV / "max_lag_correlation_tests.csv", index=False)
    families.to_csv(TAB_ADV / "fdr_hypothesis_families.csv", index=False)

    if not corr.empty:
        plot_df = corr[(corr["index"] == "oni") & (corr["season"] == "annual")]
        fig, ax = plt.subplots(figsize=(8, 5))
        for region, color in [("Andes", "#2E86AB"), ("Orinoquia", "#A23B72")]:
            sub = plot_df[plot_df["region"] == region].sort_values("lag")
            ax.plot(sub["lag"], sub["pearson_r"], "o-", label=region, color=color)
            ax.fill_between(sub["lag"], sub["pearson_ci95_low"], sub["pearson_ci95_high"], color=color, alpha=0.18)
        ax.axhline(0, color="0.3", linewidth=0.8)
        ax.set_xlabel("ONI lag (months)")
        ax.set_ylabel("Pearson r with precipitation anomaly")
        ax.set_title("Robust ONI-lag correlations with block-bootstrap CI")
        ax.legend()
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_ADV / "robust_lag_correlation_ci.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("=" * 72)
    print("ROBUST CORRELATION INFERENCE COMPLETE")
    print("=" * 72)
    print(f"Rows: {len(corr)}")
    print(f"Saved: {TAB_ADV / 'robust_lag_correlations.csv'}")
    print(f"Saved: {TAB_ADV / 'max_lag_correlation_tests.csv'}")


if __name__ == "__main__":
    main()

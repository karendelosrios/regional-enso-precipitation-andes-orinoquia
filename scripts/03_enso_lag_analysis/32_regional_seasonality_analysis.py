import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr, spearmanr

from config import DATA_PROCESSED, FIGURES_DIR, TABLES_DIR

np.random.seed(42)
FIG_ADV = FIGURES_DIR / "advanced"
TAB_ADV = TABLES_DIR / "advanced"
FIG_ADV.mkdir(parents=True, exist_ok=True)
TAB_ADV.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("SCRIPT 32: REGIONAL SEASONALITY ANALYSIS")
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

def season_std(m):
    return "DJF" if m in [12, 1, 2] else "MAM" if m in [3, 4, 5] else "JJA" if m in [6, 7, 8] else "SON"

df["season"] = df["month"].apply(season_std)

# Regional season labels
def andes_season(m):
    if m in [12, 1, 2]:
        return "Andes_dry_DJF"
    elif m in [3, 4, 5]:
        return "Andes_wet1_MAM"
    elif m in [6, 7, 8]:
        return "Andes_midyear_JJA"
    else:
        return "Andes_wet2_SON"

def orinoquia_season(m):
    if m in [12, 1, 2, 3]:
        return "Orino_dry_DJF"
    elif m in [4, 5]:
        return "Orino_onset_AM"
    elif m in [6, 7, 8]:
        return "Orino_wet_JJA"
    else:
        return "Orino_latewet_SON"

df["andes_season"] = df["month"].apply(andes_season)
df["orinoquia_season"] = df["month"].apply(orinoquia_season)

print(f"  Dataset: {df.shape[0]} meses, {df.shape[1]} columnas")
print(f"  Rango: {df['time'].min()} a {df['time'].max()}")

# ============================================================================
# 2. CLIMATOLOGY
# ============================================================================
print("\n2. CLIMATOLOGIA MENSUAL REGIONAL")

monthly_clim = []
for region_col, region_name in [("Andes", "Andes"), ("Orinoquia", "Orinoquia")]:
    for m in range(1, 13):
        vals = df[df["month"] == m][region_col].dropna()
        if len(vals) < 10:
            continue
        monthly_clim.append({
            "region": region_name, "month": m,
            "anomaly_mean": round(float(vals.mean()), 4),
            "anomaly_std": round(float(vals.std()), 4),
            "n": len(vals),
        })

clim_df = pd.DataFrame(monthly_clim)
clim_df["interpretation"] = ""
for region_name in ["Andes", "Orinoquia"]:
    sub = clim_df[clim_df["region"] == region_name]
    max_m = sub.loc[sub["anomaly_mean"].idxmax(), "month"]
    min_m = sub.loc[sub["anomaly_mean"].idxmin(), "month"]
    clim_df.loc[(clim_df["region"] == region_name) & (clim_df["month"] == max_m), "interpretation"] = "Wettest_month"
    clim_df.loc[(clim_df["region"] == region_name) & (clim_df["month"] == min_m), "interpretation"] = "Driest_month"

out_clim = TAB_ADV / "regional_monthly_climatology.csv"
clim_df.to_csv(out_clim, index=False)
print(f"  Clim table: {out_clim}")

for region_name in ["Andes", "Orinoquia"]:
    sub = clim_df[clim_df["region"] == region_name]
    max_m = sub.loc[sub["anomaly_mean"].idxmax(), "month"]
    min_m = sub.loc[sub["anomaly_mean"].idxmin(), "month"]
    range_val = float(sub["anomaly_mean"].max() - sub["anomaly_mean"].min())
    print(f"  {region_name}: wettest={max_m}, driest={min_m}, range={range_val:.4f}")

# ============================================================================
# 3. SEASON DEFINITION TABLE
# ============================================================================
print("\n3. TABLA DE DEFINICION DE TEMPORADAS")

season_defs = [
    ["Andes", "DJF", "Dec-Feb", "Standard ENSO quarter", "DJF", ""],
    ["Andes", "MAM", "Mar-May", "Standard ENSO quarter", "MAM", ""],
    ["Andes", "JJA", "Jun-Aug", "Standard ENSO quarter", "JJA", ""],
    ["Andes", "SON", "Sep-Nov", "Standard ENSO quarter", "SON", ""],
    ["Andes", "Andes_dry_DJF", "Dec-Feb", "Relatively dry period, bimodal regime", "DJF", "Lower rainfall in Andes"],
    ["Andes", "Andes_wet1_MAM", "Mar-May", "First wet season (Apr-May peak)", "MAM", "Apr-May are wettest"],
    ["Andes", "Andes_midyear_JJA", "Jun-Aug", "Mid-year dry period", "JJA", "Jun-Jul relatively drier"],
    ["Andes", "Andes_wet2_SON", "Sep-Nov", "Second wet season (Oct-Nov peak)", "SON", "Sep-Oct-Nov rainfall"],
    ["Orinoquia", "DJF", "Dec-Feb", "Standard ENSO quarter", "DJF", ""],
    ["Orinoquia", "MAM", "Mar-May", "Standard ENSO quarter", "MAM", ""],
    ["Orinoquia", "JJA", "Jun-Aug", "Standard ENSO quarter", "JJA", ""],
    ["Orinoquia", "SON", "Sep-Nov", "Standard ENSO quarter", "SON", ""],
    ["Orinoquia", "Orino_dry_DJF", "Dec-Mar", "Dry season, unimodal regime", "DJFM", "Dec-Mar lowest rainfall"],
    ["Orinoquia", "Orino_onset_AM", "Apr-May", "Onset of wet season", "AM", "Transition to wet"],
    ["Orinoquia", "Orino_wet_JJA", "Jun-Aug", "Main wet season", "JJA", "Peak rainfall months"],
    ["Orinoquia", "Orino_latewet_SON", "Sep-Nov", "Late wet / transition to dry", "SON", "Gradual decrease"],
]

defs_df = pd.DataFrame(season_defs, columns=["region", "season_label", "months",
                                               "climate_interpretation",
                                               "standard_equivalent", "notes"])
defs_df.to_csv(TAB_ADV / "regional_season_definition.csv", index=False)
print(f"  Season defs: {TAB_ADV / 'regional_season_definition.csv'}")

# ============================================================================
# 4. ENSO CORRELATIONS BY SEASON
# ============================================================================
print("\n4. CORRELACIONES ENSO POR TEMPORADA")

# Available multi-index columns
multi_idx_cols = []
for p in ["oni", "pdo", "amo", "mei", "soi", "nino12", "nino3", "nino34", "nino4"]:
    if p in df.columns:
        multi_idx_cols.append(p)

# Define season systems
season_systems = {
    "standard": {
        "Andes": [("DJF", [12, 1, 2]), ("MAM", [3, 4, 5]), ("JJA", [6, 7, 8]), ("SON", [9, 10, 11])],
        "Orinoquia": [("DJF", [12, 1, 2]), ("MAM", [3, 4, 5]), ("JJA", [6, 7, 8]), ("SON", [9, 10, 11])],
    },
    "regional": {
        "Andes": [("andes_dry_DJF", [12, 1, 2]), ("andes_wet1_MAM", [3, 4, 5]),
                   ("andes_midyear_JJA", [6, 7, 8]), ("andes_wet2_SON", [9, 10, 11])],
        "Orinoquia": [("orino_dry_DJF", [12, 1, 2, 3]), ("orino_onset_AM", [4, 5]),
                      ("orino_wet_JJA", [6, 7, 8]), ("orino_latewet_SON", [9, 10, 11])],
    },
}

corr_results = []
for region_col, region_name in [("Andes", "Andes"), ("Orinoquia", "Orinoquia")]:
    for sys_name, sys_dict in season_systems.items():
        for label, months in sys_dict[region_name]:
            mask = df["month"].isin(months)
            sdf = df[mask].dropna(subset=[region_col])
            if len(sdf) < 20:
                continue

            # ONI correlation
            valid = sdf[region_col].notna() & sdf["oni"].notna()
            if valid.sum() < 20:
                continue
            r_oni, p_oni = pearsonr(sdf[region_col][valid].values.astype(float),
                                     sdf["oni"][valid].values.astype(float))
            sp_oni, _ = spearmanr(sdf[region_col][valid], sdf["oni"][valid])

            # Best ONI lag
            best_lag, best_lag_r, best_lag_p = 0, r_oni, p_oni
            for lag in range(1, 7):
                lc = f"oni_lag_{lag}"
                if lc not in sdf.columns:
                    continue
                v = sdf[[region_col, lc]].dropna()
                if len(v) < 20:
                    continue
                rl, pl = pearsonr(v[region_col].values.astype(float),
                                  v[lc].values.astype(float))
                if abs(rl) > abs(best_lag_r):
                    best_lag, best_lag_r, best_lag_p = lag, rl, pl

            # Best multi-index
            best_idx, best_idx_r = "", 0
            for c in multi_idx_cols:
                if c == "oni":
                    continue
                v = sdf[[region_col, c]].dropna()
                if len(v) < 20:
                    continue
                ri, _ = pearsonr(v[region_col].values.astype(float),
                                 v[c].values.astype(float))
                if abs(ri) > abs(best_idx_r):
                    best_idx, best_idx_r = c, ri

            corr_results.append({
                "region": region_name,
                "season_system": sys_name,
                "season_label": label,
                "months": "-".join(str(m) for m in months),
                "n": len(sdf),
                "r_oni": round(r_oni, 4),
                "p_oni": round(p_oni, 6),
                "spearman_oni": round(sp_oni, 4),
                "best_lag": best_lag,
                "best_lag_r": round(best_lag_r, 4),
                "best_lag_p": round(best_lag_p, 6),
                "best_index_available": best_idx if best_idx else "oni",
                "best_index_r": round(best_idx_r, 4) if best_idx else round(r_oni, 4),
                "interpretation": "",
            })

corr_df = pd.DataFrame(corr_results)

# Add interpretations
for region_name in ["Andes", "Orinoquia"]:
    sub = corr_df[corr_df["region"] == region_name]
    for _, row in sub.iterrows():
        lbl = row["season_label"]
        if "dry" in lbl.lower():
            corr_df.loc[(corr_df["region"] == region_name) &
                        (corr_df["season_label"] == lbl), "interpretation"] = "Dry season, ENSO signal baseline"
        elif "wet1" in lbl or "wet2" in lbl:
            corr_df.loc[(corr_df["region"] == region_name) &
                        (corr_df["season_label"] == lbl), "interpretation"] = "Wet season, bimodal regime"
        elif "onset" in lbl:
            corr_df.loc[(corr_df["region"] == region_name) &
                        (corr_df["season_label"] == lbl), "interpretation"] = "Transition to wet, ENSO onset signal"
        elif "wet" in lbl and "late" not in lbl:
            corr_df.loc[(corr_df["region"] == region_name) &
                        (corr_df["season_label"] == lbl), "interpretation"] = "Main wet season, unimodal regime"
        elif "latewet" in lbl:
            corr_df.loc[(corr_df["region"] == region_name) &
                        (corr_df["season_label"] == lbl), "interpretation"] = "Late wet / transition to dry"

out_corr = TAB_ADV / "regional_seasonal_enso_correlations.csv"
corr_df.to_csv(out_corr, index=False)
print(f"  Correlations: {out_corr}")
print(corr_df.to_string(index=False))

# ============================================================================
# 5. SUMMARY TABLE FOR MANUSCRIPT
# ============================================================================
print("\n5. TABLA RESUMEN PARA MANUSCRITO")

summary_rows = [
    ["Andes", "Bimodal", "DJF (Dec-Feb)", "MAM (Mar-May)", "SON (Sep-Nov)",
     "DJF (r strongest)", "Andes: ENSO sensitive in DJF; MAM/SON are wet seasons"],
    ["Orinoquia", "Unimodal", "DJFM (Dec-Mar)", "JJA (Jun-Aug)", "SON (Sep-Nov)",
     "JJA (multi-index helps)", "Orinoquia: dry in DJF, wet in JJA; weak ONI signal"],
]

sum_df = pd.DataFrame(summary_rows, columns=["region", "rainfall_regime", "dry_season",
                                              "wet_season_1", "wet_season_2_or_wet_core",
                                              "enso_sensitive_season", "key_message"])
sum_df.to_csv(TAB_ADV / "seasonality_summary_for_manuscript.csv", index=False)
print(f"  Summary: {TAB_ADV / 'seasonality_summary_for_manuscript.csv'}")

# ============================================================================
# 6. FIGURES
# ============================================================================
print("\n6. FIGURAS")

# --- Fig 32a: Regional climatology cycle ---
fig, ax = plt.subplots(figsize=(10, 5))
for region_name, color, ls in [("Andes", "#2E86AB", "-"), ("Orinoquia", "#A23B72", "--")]:
    sub = clim_df[clim_df["region"] == region_name]
    ax.plot(sub["month"], sub["anomaly_mean"], color=color, ls=ls, lw=2,
            marker="o", label=region_name)
    ax.fill_between(sub["month"],
                    sub["anomaly_mean"] - sub["anomaly_std"],
                    sub["anomaly_mean"] + sub["anomaly_std"],
                    color=color, alpha=0.1)

# Regional season shading for Andes
and_wet1 = ax.axvspan(3.5, 5.5, color="#2E86AB", alpha=0.08, label="Andes wet1")
and_dry_mid = ax.axvspan(6.5, 8.5, color="#2E86AB", alpha=0.05, label="Andes mid dry")
and_wet2 = ax.axvspan(9.5, 11.5, color="#2E86AB", alpha=0.08, label="Andes wet2")
and_djf_dry = ax.axvspan(12.5, 13.5, color="#2E86AB", alpha=0.04, label="Andes DJF dry")
and_djf_dry2 = ax.axvspan(1.5, 2.5, color="#2E86AB", alpha=0.04)

# Orinoquia shading
ori_dry = ax.axvspan(12.5, 13.5, color="#A23B72", alpha=0.07, label="Orino dry")
ori_dry2 = ax.axvspan(1.5, 3.5, color="#A23B72", alpha=0.07)
ori_onset = ax.axvspan(4.5, 5.5, color="#A23B72", alpha=0.05, label="Orino onset")
ori_wet = ax.axvspan(6.5, 8.5, color="#A23B72", alpha=0.08, label="Orino wet")
ori_late = ax.axvspan(9.5, 11.5, color="#A23B72", alpha=0.05, label="Orino late wet")

ax.set_xlabel("Month")
ax.set_ylabel("Mean standardized anomaly")
ax.set_title("Regional Monthly Cycle with Interpretive Seasons")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.axhline(0, color="gray", linewidth=0.5)
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
fig.savefig(FIG_ADV / "fig32_regional_seasonality_climatology.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: fig32_regional_seasonality_climatology.png")

# --- Fig 32b: Standard vs regional correlation comparison ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, region_name in zip(axes, ["Andes", "Orinoquia"]):
    sub = corr_df[corr_df["region"] == region_name]
    std_sub = sub[sub["season_system"] == "standard"]
    reg_sub = sub[sub["season_system"] == "regional"]

    x_pos = np.arange(len(std_sub))
    width = 0.35

    std_r = [std_sub[std_sub["season_label"] == s]["r_oni"].values[0]
             if len(std_sub[std_sub["season_label"] == s]) > 0 else 0
             for s in std_sub["season_label"]]
    reg_r = [reg_sub[reg_sub["season_label"] == s]["r_oni"].values[0]
             if len(reg_sub[reg_sub["season_label"] == s]) > 0 else 0
             for s in reg_sub["season_label"]]

    ax.bar(x_pos - width/2, std_r, width, label="Standard (DJF/MAM/JJA/SON)", color="#1f77b4", alpha=0.8)
    ax.bar(x_pos + width/2, reg_r, width, label="Regional interpretive", color="#d62728", alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s[:8] for s in std_sub["season_label"]], fontsize=8, rotation=20)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_ylabel("r(ONI)")
    ax.set_title(region_name)
    ax.legend(fontsize=7)

plt.suptitle("Standard vs Regional Season ONI Correlations", fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_ADV / "fig32_standard_vs_regional_season_correlations.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: fig32_standard_vs_regional_season_correlations.png")

# --- Fig 32c: Best lag by regional season ---
fig, ax = plt.subplots(figsize=(8, 4))
reg_sub = corr_df[corr_df["season_system"] == "regional"]
x_pos = np.arange(len(reg_sub))
colors_lag = ["#2E86AB" if r == "Andes" else "#A23B72" for r in reg_sub["region"]]
ax.bar(x_pos, reg_sub["best_lag"], color=colors_lag, alpha=0.8)
ax.set_xticks(x_pos)
labels = [f"{r['region'][:4]}-{r['season_label'][:8]}" for _, r in reg_sub.iterrows()]
ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
ax.set_ylabel("Best ONI lag (months)")
ax.set_title("Best ONI Lag by Regional Season")
ax.set_ylim(0, 7)
# Annotate best index
for i, (_, row) in enumerate(reg_sub.iterrows()):
    ax.text(i, row["best_lag"] + 0.2, f"{row['best_index_available'][:8]}\n{row['best_index_r']:.2f}",
            fontsize=5, ha="center", va="bottom")
plt.tight_layout()
fig.savefig(FIG_ADV / "fig32_best_lag_by_regional_season.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: fig32_best_lag_by_regional_season.png")

# ============================================================================
# 7. SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("ARCHIVOS GENERADOS")
print("=" * 60)
for f in sorted(FIG_ADV.glob("fig32_*.png")):
    print(f"  {f.name}")
for f in sorted(TAB_ADV.glob("regional_*.csv")):
    print(f"  {f.name}")
for f in sorted(TAB_ADV.glob("seasonality_*.csv")):
    print(f"  {f.name}")
print("\nPROCESO COMPLETADO.")

"""Build the Article 1 physical interpretability synthesis figure.

The main manuscript needs one compact interpretability figure, not a full SHAP
gallery. This figure summarizes predictor families and the signed strongest
predictor within each family. Values describe predictive contribution, not
causal effects.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
TABLE_PATH = BASE_DIR / "outputs" / "tables" / "paper_tables" / "table5_interpretability_summary.csv"
OUT_DIR = BASE_DIR / "outputs" / "figures" / "paper"
OUT_PATH = OUT_DIR / "fig09_seasonal_explainability.png"

REGIONS = ["Andes", "Orinoquia"]
REGION_COLORS = {"Andes": "#2f6f8f", "Orinoquia": "#b36b32"}

FAMILY_MAP = {
    "ENSO": "ENSO",
    "Humedad": "Humidity",
    "Temperatura": "Temperature",
    "Circulacion": "Circulation",
    "Presion": "Pressure",
}
FAMILY_ORDER = ["ENSO", "Humidity", "Temperature", "Circulation", "Pressure"]
FAMILY_COLORS = {
    "ENSO": "#4a79a8",
    "Humidity": "#4e8c6a",
    "Temperature": "#c96a4a",
    "Circulation": "#7a6f9b",
    "Pressure": "#a77a4d",
}
PREDICTOR_LABELS = {
    "oni_lag_1": "ONI lag 1",
    "oni_lag_2": "ONI lag 2",
    "q_andes_kgkg": "Specific humidity",
    "d2m_orinoquia": "2-m dewpoint",
    "t2m_andes": "2-m temperature",
    "t2m_orinoquia": "2-m temperature",
    "v10_andes": "10-m meridional wind",
    "v10_orinoquia": "10-m meridional wind",
    "msl_andes": "Mean sea-level pressure",
    "sp_orinoquia": "Surface pressure",
}


def load_interpretability() -> pd.DataFrame:
    if not TABLE_PATH.exists():
        raise FileNotFoundError(TABLE_PATH)
    df = pd.read_csv(TABLE_PATH)
    df["family"] = df["predictor_family"].map(FAMILY_MAP).fillna(df["predictor_family"])
    df["family"] = pd.Categorical(df["family"], FAMILY_ORDER, ordered=True)
    df["strongest_label"] = df["strongest_predictor"].map(PREDICTOR_LABELS).fillna(df["strongest_predictor"])
    return df.sort_values(["region", "family"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    interp = load_interpretability()

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 8.1,
        }
    )

    fig = plt.figure(figsize=(8.4, 5.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.12], wspace=0.52, hspace=0.52)
    ax_family = fig.add_subplot(gs[0, :])
    ax_andes = fig.add_subplot(gs[1, 0])
    ax_orino = fig.add_subplot(gs[1, 1])

    x = np.arange(len(FAMILY_ORDER))
    width = 0.34
    for offset, region in [(-width / 2, "Andes"), (width / 2, "Orinoquia")]:
        sub = interp[interp["region"] == region].set_index("family").reindex(FAMILY_ORDER)
        ax_family.bar(
            x + offset,
            sub["sum_abs_contribution"],
            width=width,
            color=REGION_COLORS[region],
            label=region,
            alpha=0.92,
        )
    ax_family.text(0.0, 1.03, "(a)", transform=ax_family.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold")
    ax_family.set_xticks(x, FAMILY_ORDER)
    ax_family.set_ylabel("Summed absolute\nstandardized contribution")
    ax_family.grid(True, axis="y", alpha=0.28)
    ax_family.grid(False, axis="x")
    ax_family.legend(frameon=False, loc="upper right", ncol=2, borderaxespad=0.2, handlelength=1.8)
    for spine in ["top", "right"]:
        ax_family.spines[spine].set_visible(False)

    def plot_region(ax: plt.Axes, region: str, panel: str) -> None:
        sub = interp[interp["region"] == region].copy()
        sub = sub.sort_values("strongest_coefficient")
        colors = [FAMILY_COLORS.get(str(f), "0.5") for f in sub["family"]]
        y = np.arange(len(sub))
        ax.axvline(0, color="0.25", linewidth=0.8)
        ax.barh(y, sub["strongest_coefficient"], color=colors, alpha=0.90)
        ax.set_yticks(y, sub["strongest_label"])
        ax.set_xlabel("Signed standardized coefficient")
        ax.text(
            0.0,
            1.03,
            f"({panel})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=REGION_COLORS[region],
        )
        ax.grid(True, axis="x", alpha=0.25)
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", labelsize=8.3)
        ax.tick_params(axis="x", labelsize=8.3)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    max_abs_coef = float(np.ceil(interp["strongest_coefficient"].abs().max() * 10) / 10)
    plot_region(ax_andes, "Andes", "b")
    plot_region(ax_orino, "Orinoquia", "c")
    for ax in [ax_andes, ax_orino]:
        ax.set_xlim(-max_abs_coef, max_abs_coef)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.965, bottom=0.13)

    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

"""Refine geography figures for Article 1.

This script creates a cleaner study-area map for the manuscript and
submission kit. It emphasizes Colombia, departmental boundaries, and the
Andes/Orinoquia study polygons without relying on a noisy elevation backdrop.
"""

from __future__ import annotations

from pathlib import Path
import math
import sys
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES_DIR, REGIONS_DIR, SHAPEFILES_DIR, TABLES_DIR, DATA_RAW

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

PAPER_DIR = FIGURES_DIR / "paper"
ADV_DIR = FIGURES_DIR / "advanced"
TAB_ADV = TABLES_DIR / "advanced"
PAPER_DIR.mkdir(parents=True, exist_ok=True)
ADV_DIR.mkdir(parents=True, exist_ok=True)
TAB_ADV.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Andes": "#2E86AB",
    "Orinoquia": "#A23B72",
}


def load_departments() -> gpd.GeoDataFrame:
    """Load the best available Colombia department polygons."""
    igac_path = DATA_RAW / "IGAC" / "Carto100000_Colombia_DI_2022_shp" / "Limite_Departamental.shp"
    if igac_path.exists():
        departments = gpd.read_file(igac_path)
    else:
        departments = gpd.read_file(SHAPEFILES_DIR / "departamento.shp")
        if departments.crs is None:
            departments = departments.set_crs("EPSG:4326")
    return departments.to_crs("EPSG:4326")


def add_scale_bar(ax, length_km: int = 200, loc: tuple[float, float] = (0.08, 0.08)) -> None:
    """Add a simple longitude-based scale bar."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x0 = xlim[0] + loc[0] * (xlim[1] - xlim[0])
    y0 = ylim[0] + loc[1] * (ylim[1] - ylim[0])
    lat = max(min(y0, 11), -3)
    km_per_degree = 111.32 * max(0.25, abs(math.cos(math.radians(lat))))
    length_deg = length_km / km_per_degree
    ax.plot([x0, x0 + length_deg], [y0, y0], color="#222222", linewidth=2.0, solid_capstyle="butt")
    ax.plot([x0, x0], [y0 - 0.05, y0 + 0.05], color="#222222", linewidth=1.5)
    ax.plot([x0 + length_deg, x0 + length_deg], [y0 - 0.05, y0 + 0.05], color="#222222", linewidth=1.5)
    ax.text(x0 + length_deg / 2, y0 + 0.12, f"{length_km} km", ha="center", va="bottom", fontsize=8)


def add_north_arrow(ax) -> None:
    ax.annotate(
        "N",
        xy=(0.92, 0.83),
        xytext=(0.92, 0.70),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#222222"),
    )


def style_geo_axis(ax) -> None:
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, color="#d7d7d7", linewidth=0.45, linestyle="--", alpha=0.7)
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)


def plot_base(ax, departments: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, zoom: bool = False) -> None:
    departments.plot(ax=ax, color="#f4f1ec", edgecolor="#c9c9c9", linewidth=0.35)
    departments.dissolve().boundary.plot(ax=ax, color="#222222", linewidth=1.0)

    for _, row in regions.iterrows():
        region = str(row["region"])
        color = COLORS.get(region, "#777777")
        gpd.GeoDataFrame([row], geometry="geometry", crs=regions.crs).plot(
            ax=ax,
            facecolor=color,
            edgecolor="#1b1b1b",
            linewidth=1.3 if zoom else 1.0,
            alpha=0.72,
        )

    for _, row in regions.iterrows():
        point = row.geometry.representative_point()
        ax.text(
            point.x,
            point.y,
            str(row["region"]),
            ha="center",
            va="center",
            fontsize=10 if zoom else 8,
            fontweight="bold",
            color="white",
            path_effects=[],
        )

    ax.scatter([-74.0721], [4.7110], marker="^", s=42 if zoom else 30, color="#111111", zorder=5)
    ax.text(-73.85, 4.77, "Bogota", fontsize=8 if zoom else 7, color="#111111", va="center")

    if zoom:
        ax.set_xlim(-79.2, -66.7)
        ax.set_ylim(0.0, 10.2)
        add_scale_bar(ax, 200)
    else:
        ax.set_xlim(-79.8, -66.6)
        ax.set_ylim(-4.6, 13.0)
        add_scale_bar(ax, 300)
    add_north_arrow(ax)
    style_geo_axis(ax)


def build_study_area_figure() -> None:
    departments = load_departments()
    regions = gpd.read_file(REGIONS_DIR / "regions_andes_orinoquia.geojson").to_crs("EPSG:4326")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 5.8),
        gridspec_kw={"width_ratios": [0.92, 1.08]},
        constrained_layout=True,
    )
    plot_base(axes[0], departments, regions, zoom=False)
    axes[0].set_title("(a) Colombia and study domains", loc="left", fontsize=11, fontweight="bold")

    plot_base(axes[1], departments, regions, zoom=True)
    axes[1].set_title("(b) Andes-Orinoquia study polygons", loc="left", fontsize=11, fontweight="bold")

    legend_handles = [
        Patch(facecolor=COLORS["Andes"], edgecolor="#1b1b1b", alpha=0.72, label="Andes"),
        Patch(facecolor=COLORS["Orinoquia"], edgecolor="#1b1b1b", alpha=0.72, label="Orinoquia"),
        Patch(facecolor="#f4f1ec", edgecolor="#c9c9c9", label="Other departments"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#111111", markersize=8, label="Bogota"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower left", fontsize=8, frameon=True, framealpha=0.95)

    fig.suptitle("Study Area: Colombian Andes and Orinoquia", fontsize=13, fontweight="bold")
    outputs = [
        PAPER_DIR / "fig01_study_area.png",
        PAPER_DIR / "fig01_study_area_refined.png",
        ADV_DIR / "figS_study_area_refined.png",
    ]
    for out in outputs:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved: {out}")
    plt.close(fig)

    summary_rows = []
    regions_proj = regions.to_crs("EPSG:3116")
    for _, row in regions_proj.iterrows():
        summary_rows.append(
            {
                "region": row["region"],
                "area_km2": float(row.geometry.area / 1_000_000),
                "geometry_source": "regions_andes_orinoquia.geojson",
                "department_boundary_source": "IGAC 2022 departmental limits",
            }
        )
    out_table = TAB_ADV / "study_region_geography_summary.csv"
    pd.DataFrame(summary_rows).to_csv(out_table, index=False)
    print(f"Saved: {out_table}")


def main() -> None:
    print("=" * 70)
    print("REFINED GEOGRAPHY FIGURES")
    print("=" * 70)
    build_study_area_figure()
    print("Done.")


if __name__ == "__main__":
    main()

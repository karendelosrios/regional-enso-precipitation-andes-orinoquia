"""Build the requested eight-figure Article 1 narrative set.

The figures are built from current processed station, CHIRPS, ONI, and model
outputs. IDEAM gridded products are not used as a main visual axis in these
figures; station-pixel comparisons are used for the IDEAM validation figures.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import warnings

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, FIGURES_DIR, REGIONS_DIR, TABLES_DIR, DATA_RAW, SHAPEFILES_DIR

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")

BASE_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = FIGURES_DIR / "paper"
ADV_DIR = FIGURES_DIR / "advanced"
MANUSCRIPT_FIGURES = BASE_DIR / "hidrologia_paper_v2" / "manuscript" / "figures"
FINAL_FIGURES = BASE_DIR / "hidrologia_paper_v2" / "final_submission_package" / "manuscript" / "figures"

COLORS = {"Andes": "#2f6f8f", "Orinoquia": "#b36b32"}
REGION_EDGE = {"Andes": "#2f6f8f", "Orinoquia": "#b36b32"}
ENSO_PHASE_COLORS = {"El Nino": "#c96a4a", "Neutral": "#d8d2c5", "La Nina": "#4a79a8"}
CLIM_CMAP = "GnBu"
ANOMALY_CMAP = "BrBG"
VALIDATION_CMAP = "cividis"
BIAS_CMAP = LinearSegmentedColormap.from_list("station_pixel_bias", ["#b36b32", "#f4f1eb", "#2f6f8f"])
SEASONS = ["DJF", "MAM", "JJA", "SON"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.dpi": 150,
        }
    )


def load_departments() -> gpd.GeoDataFrame:
    igac_path = DATA_RAW / "IGAC" / "Carto100000_Colombia_DI_2022_shp" / "Limite_Departamental.shp"
    if igac_path.exists():
        departments = gpd.read_file(igac_path)
    else:
        departments = gpd.read_file(SHAPEFILES_DIR / "departamento.shp")
        if departments.crs is None:
            departments = departments.set_crs("EPSG:4326")
    return departments.to_crs("EPSG:4326")


def load_regions() -> gpd.GeoDataFrame:
    return gpd.read_file(REGIONS_DIR / "regions_andes_orinoquia.geojson").to_crs("EPSG:4326")


def plot_boundaries(ax: plt.Axes, departments: gpd.GeoDataFrame, regions: gpd.GeoDataFrame) -> None:
    departments.boundary.plot(ax=ax, color="#b8b8b8", linewidth=0.25, zorder=3)
    departments.dissolve().boundary.plot(ax=ax, color="#222222", linewidth=0.9, zorder=4)
    for _, row in regions.iterrows():
        color = REGION_EDGE.get(str(row["region"]), "#444444")
        gpd.GeoDataFrame([row], geometry="geometry", crs=regions.crs).boundary.plot(
            ax=ax, color=color, linewidth=1.4, zorder=5
        )
    ax.set_xlim(-79.5, -66.7)
    ax.set_ylim(-4.4, 12.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, color="#dddddd", linestyle="--", linewidth=0.35, alpha=0.7)


def format_lon(value: float, _pos=None) -> str:
    hemi = "W" if value < 0 else "E"
    return f"{abs(value):.0f}°{hemi}"


def format_lat(value: float, _pos=None) -> str:
    if abs(value) < 1e-6:
        return "0°"
    hemi = "S" if value < 0 else "N"
    return f"{abs(value):.0f}°{hemi}"


def annual_chirps_climatology() -> xr.DataArray:
    ds = xr.open_dataset(DATA_PROCESSED / "chirps_climatology.nc")
    annual = ds["precip_mean"].sum("month")
    annual.load()
    ds.close()
    return annual


def build_fig01_study_area() -> Path:
    departments = load_departments()
    regions = load_regions()
    annual = annual_chirps_climatology()
    annual_filled = xr.DataArray(
        annual.to_pandas().interpolate(axis=1, limit_direction="both").interpolate(axis=0, limit_direction="both"),
        dims=annual.dims,
        coords=annual.coords,
        attrs=annual.attrs,
    )
    annual_filled = xr.DataArray(
        gaussian_filter(annual_filled.values, sigma=1.0),
        dims=annual.dims,
        coords=annual.coords,
        attrs=annual.attrs,
    )

    lon2d, lat2d = np.meshgrid(annual_filled["longitude"].values, annual_filled["latitude"].values)
    country = departments.dissolve().geometry.iloc[0]
    mask = region_mask(lon2d, lat2d, country)
    annual_masked = annual_filled.where(xr.DataArray(mask, coords=annual_filled.coords, dims=annual_filled.dims))

    fig, ax = plt.subplots(figsize=(6.8, 7.9), constrained_layout=True)
    departments.plot(ax=ax, facecolor="#f6f3ee", edgecolor="#c8c2b9", linewidth=0.24, zorder=1)
    mesh = ax.imshow(
        np.ma.masked_invalid(annual_masked.values),
        extent=[
            float(annual_masked["longitude"].min()),
            float(annual_masked["longitude"].max()),
            float(annual_masked["latitude"].min()),
            float(annual_masked["latitude"].max()),
        ],
        origin="lower" if annual_masked["latitude"].values[0] < annual_masked["latitude"].values[-1] else "upper",
        cmap=CLIM_CMAP,
        vmin=float(annual_masked.quantile(0.03)),
        vmax=float(annual_masked.quantile(0.97)),
        interpolation="bilinear",
        zorder=2,
    )
    departments.boundary.plot(ax=ax, color="#bdb8af", linewidth=0.22, zorder=3)
    departments.dissolve().boundary.plot(ax=ax, color="#2b2b2b", linewidth=0.9, zorder=4)

    for _, row in regions.iterrows():
        region = str(row["region"])
        region_gdf = gpd.GeoDataFrame([row], geometry="geometry", crs=regions.crs)
        region_gdf.plot(
            ax=ax,
            facecolor=COLORS.get(region, "#777777"),
            edgecolor=REGION_EDGE.get(region, "#444444"),
            alpha=0.26,
            linewidth=1.8,
            zorder=5,
        )
        point = row.geometry.representative_point()
        ax.text(
            point.x,
            point.y,
            region,
            ha="center",
            va="center",
            fontsize=9.2,
            weight="bold",
            color="#ffffff",
            bbox={"facecolor": REGION_EDGE.get(region, "#444444"), "edgecolor": "none", "alpha": 0.82, "pad": 2.2},
            zorder=6,
        )

    ax.set_xlim(-79.5, -66.7)
    ax.set_ylim(-4.4, 12.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(-78, -65, 3))
    ax.set_yticks(np.arange(-3, 13, 3))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_lon))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_lat))
    ax.tick_params(axis="both", which="major", labelsize=7.6, length=3.0, color="#565656")
    ax.set_xlabel("Longitude", fontsize=8.2, labelpad=3)
    ax.set_ylabel("Latitude", fontsize=8.2, labelpad=3)
    ax.grid(True, color="#ffffff", linestyle="-", linewidth=0.32, alpha=0.72)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#3a3a3a")
        spine.set_linewidth(0.8)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.018)
    cbar.set_label("CHIRPS annual precipitation (mm yr$^{-1}$), 1981-2010", fontsize=8.4)
    cbar.ax.tick_params(labelsize=7.8)

    out = PAPER_DIR / "fig01_study_area.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def region_mask(lons: np.ndarray, lats: np.ndarray, geometry) -> np.ndarray:
    try:
        from shapely import contains_xy

        mask = np.zeros(lons.shape, dtype=bool)
        geoms = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        for geom in geoms:
            mask |= contains_xy(geom, lons, lats)
        return mask
    except Exception:
        from matplotlib.path import Path as MplPath

        mask = np.zeros(lons.shape, dtype=bool)
        points = np.column_stack([lons.ravel(), lats.ravel()])
        geoms = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        for geom in geoms:
            coords = np.asarray(geom.exterior.coords)
            mask |= MplPath(coords).contains_points(points).reshape(lons.shape)
        return mask


def build_fig02_station_network() -> Path:
    departments = load_departments()
    regions = load_regions()
    stations = pd.read_csv(TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_station.csv")
    stations = stations[stations["project_region"].isin(["Andes", "Orinoquia"])].copy()
    stations = stations[stations["n_months"] >= 60].copy()
    bias_limit = float(np.nanquantile(np.abs(stations["bias_mm"]), 0.95))
    bias_limit = max(50.0, min(180.0, bias_limit))

    fig, ax_map = plt.subplots(figsize=(6.8, 7.9), constrained_layout=True)

    departments.plot(ax=ax_map, facecolor="#f6f3ee", edgecolor="#c8c2b9", linewidth=0.24, zorder=1)
    plot_boundaries(ax_map, departments, regions)
    sc = ax_map.scatter(
        stations["longitude"],
        stations["latitude"],
        s=np.clip(stations["n_months"] / 32, 9, 24),
        c=stations["bias_mm"],
        cmap=BIAS_CMAP,
        norm=TwoSlopeNorm(vmin=-bias_limit, vcenter=0, vmax=bias_limit),
        edgecolor="#ffffff",
        linewidth=0.18,
        alpha=0.78,
        zorder=6,
    )
    ax_map.set_xticks(np.arange(-78, -65, 3))
    ax_map.set_yticks(np.arange(-3, 13, 3))
    ax_map.xaxis.set_major_formatter(mticker.FuncFormatter(format_lon))
    ax_map.yaxis.set_major_formatter(mticker.FuncFormatter(format_lat))
    ax_map.tick_params(axis="both", which="major", labelsize=7.6, length=3.0, color="#565656")
    ax_map.set_xlabel("Longitude", fontsize=8.2, labelpad=3)
    ax_map.set_ylabel("Latitude", fontsize=8.2, labelpad=3)
    cbar = fig.colorbar(sc, ax=ax_map, fraction=0.045, pad=0.018)
    cbar.set_label("Mean monthly difference: CHIRPS - IDEAM (mm)", fontsize=8.4)
    cbar.ax.tick_params(labelsize=7.8)

    handles = [
        Patch(facecolor="none", edgecolor=REGION_EDGE["Andes"], linewidth=1.6, label="Andes domain"),
        Patch(facecolor="none", edgecolor=REGION_EDGE["Orinoquia"], linewidth=1.6, label="Orinoquia domain"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#f4f1eb", markeredgecolor="#666666", label="IDEAM station"),
    ]
    ax_map.legend(handles=handles, loc="lower left", fontsize=8, frameon=True, framealpha=0.95)

    out = PAPER_DIR / "fig02_ideam_station_network.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig03_station_agreement_summary() -> Path:
    stations = pd.read_csv(TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_station.csv")
    summary = pd.read_csv(TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region.csv")
    stations = stations[stations["project_region"].isin(["Andes", "Orinoquia"])].copy()
    stations = stations[stations["n_months"] >= 60].copy()

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    regions_order = ["Andes", "Orinoquia"]
    rng = np.random.default_rng(42)
    panels = [
        (axes[0], "r", "Station-pixel Pearson r", 0, 1.0, "a"),
        (axes[1], "rmse_mm", "Monthly RMSE (mm)", 0, 260, "b"),
    ]

    for ax, metric, ylabel, ymin, ymax, letter in panels:
        data = [stations.loc[stations["project_region"] == region, metric].dropna().values for region in regions_order]
        box = ax.boxplot(
            data,
            positions=np.arange(len(regions_order)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.4},
            boxprops={"linewidth": 1.0, "color": "#444444"},
            whiskerprops={"linewidth": 1.0, "color": "#444444"},
            capprops={"linewidth": 1.0, "color": "#444444"},
        )
        for patch, region in zip(box["boxes"], regions_order):
            patch.set_facecolor(COLORS[region])
            patch.set_alpha(0.30)

        for i, region in enumerate(regions_order):
            vals = stations.loc[stations["project_region"] == region, metric].dropna().values
            if len(vals) > 750:
                vals = rng.choice(vals, size=750, replace=False)
            x = rng.normal(i, 0.035, size=len(vals))
            ax.scatter(x, vals, s=8, color=COLORS[region], alpha=0.16, edgecolor="none", zorder=2)
            row = summary[summary["project_region"] == region].iloc[0]
            if metric == "r":
                label = f"median r={row['median_r']:.2f}"
                y = float(row["median_r"]) + 0.085
            else:
                label = f"RMSE={row['median_rmse_mm']:.1f} mm"
                y = float(row["median_rmse_mm"]) + 28
            ax.text(i, min(y, ymax - 0.06 * (ymax - ymin)), label, ha="center", va="bottom", fontsize=8.0)

        xtick_labels = [
            f"{region}\nn={int(summary.loc[summary['project_region'] == region, 'n_stations'].iloc[0])}"
            for region in regions_order
        ]
        ax.set_xticks(np.arange(len(regions_order)), xtick_labels)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(ylabel)
        ax.text(
            0.02,
            0.97,
            f"({letter})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
        )
        ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.5, alpha=0.7)
        ax.spines["left"].set_color("#444444")
        ax.spines["bottom"].set_color("#444444")

    out = PAPER_DIR / "fig03_ideam_station_agreement_summary.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def sample_by_region(path: Path, cols: list[str], n_per_region: int = 9000) -> pd.DataFrame:
    chunks = []
    rng = np.random.default_rng(42)
    for chunk in pd.read_csv(path, usecols=cols, chunksize=250_000):
        chunk = chunk[chunk["project_region"].isin(["Andes", "Orinoquia"])]
        for _, sub in chunk.groupby("project_region"):
            if len(sub) > 0:
                chunks.append(sub.sample(min(len(sub), max(200, n_per_region // 10)), random_state=int(rng.integers(0, 1_000_000))))
    df = pd.concat(chunks, ignore_index=True)
    sampled = []
    for region, sub in df.groupby("project_region"):
        keep = sub.sample(min(len(sub), n_per_region), random_state=42).copy()
        keep["project_region"] = region
        sampled.append(keep)
    return pd.concat(sampled, ignore_index=True)


def build_fig03_station_validation() -> Path:
    pairs_path = DATA_PROCESSED / "chirps_ideam_station_pairs_monthly.csv"
    summary = pd.read_csv(TABLES_DIR / "advanced" / "chirps_ideam_station_validation_by_region.csv")
    sample = sample_by_region(
        pairs_path,
        ["project_region", "month", "ideam_precip_mm", "chirps_precip_mm", "residual_mm"],
        n_per_region=12000,
    )

    monthly_parts = []
    for chunk in pd.read_csv(
        pairs_path,
        usecols=["project_region", "month", "residual_mm", "abs_error_mm"],
        chunksize=300_000,
    ):
        chunk = chunk[chunk["project_region"].isin(["Andes", "Orinoquia"])]
        monthly_parts.append(
            chunk.groupby(["project_region", "month"]).agg(
                bias_mm=("residual_mm", "mean"),
                mae_mm=("abs_error_mm", "mean"),
                n=("residual_mm", "size"),
            )
        )
    monthly = pd.concat(monthly_parts).groupby(level=[0, 1]).apply(
        lambda x: pd.Series(
            {
                "bias_mm": np.average(x["bias_mm"], weights=x["n"]),
                "mae_mm": np.average(x["mae_mm"], weights=x["n"]),
                "n": x["n"].sum(),
            }
        )
    ).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    for ax, region in zip(axes[0], ["Andes", "Orinoquia"]):
        sub = sample[sample["project_region"] == region]
        row = summary[summary["project_region"] == region].iloc[0]
        ax.scatter(
            sub["ideam_precip_mm"],
            sub["chirps_precip_mm"],
            s=6,
            alpha=0.16,
            color=COLORS[region],
            edgecolor="none",
        )
        lim = np.nanpercentile(np.r_[sub["ideam_precip_mm"], sub["chirps_precip_mm"]], 99.3)
        ax.plot([0, lim], [0, lim], "--", color="0.35", linewidth=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.text(
            0.03,
            0.97,
            f"({ 'a' if region == 'Andes' else 'b' }) {region}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
        )
        ax.set_xlabel("IDEAM station precipitation (mm/month)")
        ax.set_ylabel("CHIRPS nearest-pixel precipitation (mm/month)")
        ax.text(
            0.04,
            0.96,
            f"stations={int(row['n_stations'])}\nmedian r={row['median_r']:.2f}\nRMSE={row['median_rmse_mm']:.1f} mm\nbias={row['median_bias_mm']:.1f} mm",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.9, "pad": 3},
        )
        ax.grid(True, alpha=0.2)

    ax_bias = axes[1, 0]
    ax_mae = axes[1, 1]
    for region in ["Andes", "Orinoquia"]:
        sub = monthly[monthly["project_region"] == region]
        ax_bias.plot(sub["month"], sub["bias_mm"], marker="o", linewidth=1.8, color=COLORS[region], label=region)
        ax_mae.plot(sub["month"], sub["mae_mm"], marker="o", linewidth=1.8, color=COLORS[region], label=region)
    for ax, title, ylabel in [
        (ax_bias, "(c) Mean station-pixel bias by month", "CHIRPS - IDEAM (mm/month)"),
        (ax_mae, "(d) Mean absolute error by month", "MAE (mm/month)"),
    ]:
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.set_xticks(range(1, 13), MONTH_LABELS, rotation=0)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False)

    out = PAPER_DIR / "fig03_chirps_ideam_validation_composite.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig04_anomaly_validation() -> Path:
    summary = pd.read_csv(
        TABLES_DIR / "advanced" / "chirps_ideam_station_anomaly_monthly_summary.csv",
        parse_dates=["date"],
    )
    metrics = pd.read_csv(TABLES_DIR / "advanced" / "chirps_ideam_station_anomaly_validation_by_region.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.55), sharey=True, constrained_layout=True)
    for idx, (ax, region) in enumerate(zip(axes, ["Andes", "Orinoquia"])):
        sub = summary[summary["project_region"] == region].sort_values("date").copy()
        sub["ideam_smooth"] = sub["ideam_anomaly_z"].rolling(12, center=True, min_periods=3).mean()
        sub["chirps_smooth"] = sub["chirps_anomaly_z"].rolling(12, center=True, min_periods=3).mean()
        row = metrics[metrics["project_region"] == region].iloc[0]

        ax.plot(sub["date"], sub["ideam_smooth"], color="#222222", linewidth=1.25, label="IDEAM stations")
        ax.plot(sub["date"], sub["chirps_smooth"], color=COLORS[region], linewidth=1.65, label="CHIRPS nearest pixels")
        ax.axhline(0, color="0.30", linewidth=0.75)
        ax.text(
            0.02,
            0.97,
            f"({chr(97 + idx)})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.4,
            fontweight="bold",
            color=COLORS[region],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
        )
        ax.set_xlabel("Year")
        ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.5, alpha=0.75)
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.text(
            0.04,
            0.93,
            f"r = {row['r_monthly_anomaly']:.2f}\nRMSE = {row['rmse_z']:.2f} z\nbias = {row['bias_z']:.2f} z\nmedian stations = {row['median_n_stations']:.0f}",
            transform=ax.transAxes,
            va="top",
            fontsize=7.7,
            linespacing=1.22,
            bbox={"facecolor": "white", "edgecolor": "#d8d8d8", "alpha": 0.90, "pad": 2.6},
        )
        ax.legend(frameon=False, fontsize=7.8, loc="lower right")
        ax.spines["left"].set_color("#444444")
        ax.spines["bottom"].set_color("#444444")

    axes[0].set_ylabel("Standardized precipitation anomaly (z)\n12-month running mean")
    out = PAPER_DIR / "fig04_standardized_anomaly_validation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def season_from_month(month: int) -> str:
    if month in [12, 1, 2]:
        return "DJF"
    if month in [3, 4, 5]:
        return "MAM"
    if month in [6, 7, 8]:
        return "JJA"
    return "SON"


def build_fig05_enso_phase_composites() -> Path:
    departments = load_departments()
    regions = load_regions()
    clim = xr.open_dataset(DATA_PROCESSED / "chirps_climatology.nc")
    anomalies = xr.open_dataset(DATA_PROCESSED / "chirps_anomaly_colombia.nc")
    oni = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv", usecols=["time", "oni"], parse_dates=["time"])
    oni["phase"] = np.select([oni["oni"] >= 0.5, oni["oni"] <= -0.5], ["El Nino", "La Nina"], default="Neutral")
    oni["season"] = oni["time"].dt.month.map(season_from_month)

    time_index = pd.DataFrame({"time": pd.to_datetime(anomalies["time"].values)})
    time_index = time_index.merge(oni, on="time", how="left")
    phases = ["El Nino", "Neutral", "La Nina"]
    phase_titles = {"El Nino": "El Nino", "Neutral": "Neutral", "La Nina": "La Nina"}

    seasonal_clim = {}
    for season in SEASONS:
        months = [month for month in range(1, 13) if season_from_month(month) == season]
        seasonal_clim[season] = (
            clim["precip_mean"]
            .sel(month=months)
            .mean("month")
            .coarsen(latitude=2, longitude=2, boundary="trim")
            .mean()
            .load()
        )

    da_all = anomalies["precip_anomaly"].coarsen(latitude=2, longitude=2, boundary="trim").mean()
    composites = {}
    for season in SEASONS:
        for phase in phases:
            dates = time_index[(time_index["season"] == season) & (time_index["phase"] == phase)]["time"]
            composites[(season, phase)] = da_all.sel(time=dates.values).mean("time").load()
    clim.close()
    anomalies.close()

    fig, axes = plt.subplots(4, 4, figsize=(12.6, 12.2), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.88, top=0.925, bottom=0.075, wspace=0.07, hspace=0.10)
    clim_im = None
    anom_im = None
    for i, season in enumerate(SEASONS):
        ax = axes[i, 0]
        da = seasonal_clim[season]
        clim_im = ax.pcolormesh(
            da["longitude"],
            da["latitude"],
            da,
            cmap="YlGnBu",
            shading="auto",
            vmin=0,
            vmax=420,
            zorder=1,
        )
        plot_boundaries(ax, departments, regions)
        ax.set_ylabel(season)
        for j, phase in enumerate(phases, start=1):
            ax = axes[i, j]
            da = composites[(season, phase)]
            anom_im = ax.pcolormesh(
                da["longitude"],
                da["latitude"],
                da,
                cmap=ANOMALY_CMAP,
                shading="auto",
                vmin=-1.0,
                vmax=1.0,
                zorder=1,
            )
            plot_boundaries(ax, departments, regions)
            ax.set_ylabel("")
        for j in range(4):
            if i < len(SEASONS) - 1:
                axes[i, j].set_xlabel("")
            if j > 0:
                axes[i, j].set_yticklabels([])

    cax1 = fig.add_axes([0.900, 0.56, 0.018, 0.30])
    cbar1 = fig.colorbar(clim_im, cax=cax1)
    cbar1.set_label("Mean precipitation (mm/month)")
    cax2 = fig.add_axes([0.900, 0.16, 0.018, 0.30])
    cbar2 = fig.colorbar(anom_im, cax=cax2)
    cbar2.set_label("Standardized precipitation anomaly (z)")
    out = PAPER_DIR / "fig05_spatial_climatology_enso_seasonal.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig06_regional_timeseries_alias() -> Path:
    src = PAPER_DIR / "fig06_regional_anomaly_timeseries_updated.png"
    dst = PAPER_DIR / "fig06_regional_anomaly_timeseries.png"
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copy2(src, dst)
    return dst


def build_fig07_seasonality_lag() -> Path:
    regions = load_regions()
    clim = xr.open_dataset(DATA_PROCESSED / "chirps_climatology.nc")
    lons, lats = np.meshgrid(clim["longitude"].values, clim["latitude"].values)
    cycle_rows = []
    for _, row in regions.iterrows():
        region = str(row["region"])
        mask = region_mask(lons, lats, row.geometry)
        vals = clim["precip_mean"].where(mask).mean(["latitude", "longitude"]).values
        for month, value in enumerate(vals, start=1):
            cycle_rows.append({"region": region, "month": month, "precip_mm": float(value)})
    clim.close()
    cycle = pd.DataFrame(cycle_rows)
    corr = pd.read_csv(TABLES_DIR / "advanced" / "robust_lag_correlations.csv")
    corr = corr[(corr["index"] == "oni") & (corr["season"].isin(SEASONS))].copy()

    fig = plt.figure(figsize=(11.2, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.92, 1.12], height_ratios=[1, 1])
    ax_cycle = fig.add_subplot(gs[:, 0])
    ax_andes = fig.add_subplot(gs[0, 1])
    ax_orino = fig.add_subplot(gs[1, 1])

    for region in ["Andes", "Orinoquia"]:
        sub = cycle[cycle["region"] == region]
        ax_cycle.plot(
            sub["month"],
            sub["precip_mm"],
            marker="o",
            linewidth=1.9,
            markersize=4.6,
            color=COLORS[region],
            label=region,
        )
    ax_cycle.set_xticks(range(1, 13), MONTH_LABELS)
    ax_cycle.set_xlabel("Month", fontsize=9.2)
    ax_cycle.set_ylabel("Mean precipitation (mm month$^{-1}$)", fontsize=9.2)
    ax_cycle.text(0.015, 0.985, "(a)", transform=ax_cycle.transAxes, ha="left", va="top", fontsize=9.5, fontweight="bold")
    ax_cycle.grid(True, axis="y", alpha=0.25)
    ax_cycle.legend(frameon=False, loc="upper right", handlelength=1.6, fontsize=8.8)
    ax_cycle.tick_params(labelsize=8.8)
    ax_cycle.spines["top"].set_visible(False)
    ax_cycle.spines["right"].set_visible(False)

    def plot_heatmap(ax: plt.Axes, region: str, panel: str) -> None:
        sub = corr[corr["region"] == region]
        mat = sub.pivot(index="season", columns="lag", values="pearson_r").reindex(SEASONS)
        pmat = sub.pivot(index="season", columns="lag", values="pearson_p_eff").reindex(SEASONS)
        lags = sorted(mat.columns)
        cmap = plt.get_cmap(ANOMALY_CMAP)
        norm = TwoSlopeNorm(vmin=-0.55, vcenter=0.0, vmax=0.55)
        rgba = cmap(norm(mat.values))
        rgba[pmat.values >= 0.05, :] = np.array([0.82, 0.82, 0.82, 1.0])
        ax.imshow(rgba, aspect="auto")
        ax.set_xticks(range(len(lags)), [str(int(v)) for v in lags])
        ax.set_yticks(range(len(SEASONS)), SEASONS)
        ax.set_xlabel("ONI lag (months)", fontsize=9.2)
        ax.tick_params(labelsize=8.8)
        ax.text(
            0.0,
            1.045,
            f"({panel})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=COLORS[region],
            clip_on=False,
        )
        for y, season in enumerate(SEASONS):
            for x, lag in enumerate(lags):
                r = mat.loc[season, lag]
                p = pmat.loc[season, lag]
                if abs(r) >= 0.15:
                    ax.text(
                        x,
                        y,
                        f"{r:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color="0.10" if p >= 0.05 else "white",
                    )
        ax.set_xticks(np.arange(-0.5, len(lags), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SEASONS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    plot_heatmap(ax_andes, "Andes", "b")
    plot_heatmap(ax_orino, "Orinoquia", "c")
    ax_andes.set_xlabel("")
    out = PAPER_DIR / "fig07_seasonality_and_lag_correlation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig08_model_comparison_legacy() -> Path:
    df = pd.read_csv(TABLES_DIR / "paper_tables" / "table4_temporal_validation_summary.csv")
    df = df[df["predictor_set"].isin(["baseline", "oni_only", "oni_era5", "multi_index"])].copy()
    labels = {
        "baseline": "Mean\nbaseline",
        "oni_only": "ONI\nonly",
        "oni_era5": "ONI\n+ ERA5",
        "multi_index": "Climate indices\n+ ERA5",
    }
    order = ["baseline", "oni_only", "oni_era5", "multi_index"]
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    for region in ["Andes", "Orinoquia"]:
        sub = df[df["region"] == region].set_index("predictor_set").loc[order]
        y = sub["R2"].astype(float).values
        ax.plot(
            x,
            y,
            color=COLORS[region],
            linewidth=1.9,
            marker="o",
            markersize=6.5,
            label=region,
            zorder=3,
        )
        final = y[-1]
        delta = final - y[1]
        ax.text(
            x[-1] + 0.08,
            final,
            f"{region}: $R^2$={final:.2f}, Δ$R^2$={delta:+.2f}",
            va="center",
            ha="left",
            fontsize=8.4,
            color=COLORS[region],
        )

    ax.axhline(0, color="#555555", linewidth=0.9)
    ax.set_xticks(x, [labels[item] for item in order])
    ax.set_xlim(-0.25, len(order) - 0.25 + 0.85)
    ax.set_ylim(-0.05, 0.58)
    ax.set_ylabel("Out-of-sample $R^2$ (2011-2026)")
    ax.set_xlabel("Predictor set")
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.6, alpha=0.75)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    out = PAPER_DIR / "fig08_model_comparison_unified.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig08_model_comparison() -> Path:
    model_df = pd.read_csv(TABLES_DIR / "advanced" / "model_comparison_oni_vs_multiindex.csv")
    model_df = model_df[model_df["season"].isin(SEASONS)].copy()
    skill = (
        model_df.pivot_table(
            index=["region", "season"],
            columns="model",
            values="R2_walkforward",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    skill["delta_r2"] = skill["Multi-index"] - skill["ONI-only"]
    skill = skill.rename(columns={"Multi-index": "informed_r2", "ONI-only": "oni_r2"})

    corr = pd.read_csv(TABLES_DIR / "advanced" / "robust_lag_correlations.csv")
    corr = corr[(corr["index"] == "oni") & (corr["season"].isin(SEASONS))].copy()
    best = corr.loc[corr.groupby(["region", "season"])["pearson_r"].apply(lambda s: s.abs().idxmax())]
    best = best[["region", "season", "lag", "pearson_r", "pearson_p_eff"]].copy()
    best["abs_best_r"] = best["pearson_r"].abs()

    plot_df = skill.merge(best, on=["region", "season"], how="left")

    fig, ax = plt.subplots(figsize=(6.9, 4.9), constrained_layout=True)
    default_offsets = {"DJF": (0.006, 0.006), "MAM": (0.006, -0.006), "JJA": (0.006, 0.008), "SON": (0.006, -0.008)}
    label_offsets = {
        ("Orinoquia", "MAM"): (0.014, 0.012),
        ("Orinoquia", "JJA"): (0.014, -0.012),
    }
    for region in ["Andes", "Orinoquia"]:
        sub = plot_df[plot_df["region"] == region].copy()
        sizes = 80 + np.clip(sub["informed_r2"].astype(float), 0, None) * 440
        ax.scatter(
            sub["abs_best_r"],
            sub["delta_r2"],
            s=sizes,
            color=COLORS[region],
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            label=region,
            zorder=3,
        )
        for _, row in sub.iterrows():
            dx, dy = label_offsets.get((region, str(row["season"])), default_offsets[str(row["season"])])
            ax.text(
                row["abs_best_r"] + dx,
                row["delta_r2"] + dy,
                str(row["season"]),
                fontsize=7.5,
                color=COLORS[region],
                ha="left",
                va="center",
            )

    ax.axhline(0, color="0.35", linewidth=0.9)
    ax.axvline(0.30, color="#b8b8b8", linewidth=0.8, linestyle="--")
    ax.text(0.305, 0.092, "stronger ONI\nsensitivity", fontsize=7.3, color="0.35", ha="left", va="top")
    ax.set_xlim(0.0, 0.55)
    ax.set_ylim(-0.075, 0.115)
    ax.set_xlabel("Strongest absolute ONI--precipitation correlation across lags 0--6")
    ax.set_ylabel("$\\Delta R^2$ from physically informed predictors")
    ax.grid(True, color="#dddddd", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.0, borderaxespad=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    out = PAPER_DIR / "fig08_model_comparison_unified.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def sync_requested_figures() -> None:
    MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)
    FINAL_FIGURES.mkdir(parents=True, exist_ok=True)
    names = [
        "fig01_study_area.png",
        "fig02_ideam_station_network.png",
        "fig03_ideam_station_agreement_summary.png",
        "fig04_standardized_anomaly_validation.png",
        "fig05_spatial_climatology_enso_seasonal.png",
        "fig06_regional_anomaly_timeseries.png",
        "fig07_seasonality_and_lag_correlation.png",
        "fig08_model_comparison_unified.png",
    ]
    for name in names:
        src = PAPER_DIR / name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = MANUSCRIPT_FIGURES / src.name
        shutil.copy2(src, dst)
        shutil.copy2(src, FINAL_FIGURES / src.name)


def main() -> None:
    setup_style()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        build_fig01_study_area(),
        build_fig02_station_network(),
        build_fig03_station_agreement_summary(),
        build_fig04_anomaly_validation(),
        build_fig05_enso_phase_composites(),
        build_fig06_regional_timeseries_alias(),
        build_fig07_seasonality_lag(),
        build_fig08_model_comparison(),
    ]
    sync_requested_figures()
    print("Built requested Article 1 figures:")
    for out in outputs:
        print(f"  {out}")


if __name__ == "__main__":
    main()

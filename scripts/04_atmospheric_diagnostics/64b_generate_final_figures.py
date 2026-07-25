"""
Genera Figura 10 (final): Diagnosticos atmosfericos ENSO.
Layout: 4 filas x 4 columnas = 16 paneles.
Filas: TCWV+viento, MFC 850hPa, Omega 500hPa, CAPE
Columnas: DJF, MAM, JJA, SON
"""
import sys, warnings, numpy as np, pandas as pd, xarray as xr
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["axes.unicode_minus"] = True

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROCESSED, DATA_RAW, FIGURES_DIR, REGIONS_DIR

warnings.filterwarnings("ignore")
OUTDIR = FIGURES_DIR / "atmospheric_diagnostics"
OUTDIR.mkdir(parents=True, exist_ok=True)

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
VAR_NAMES = ["TCWV+viento", "MFC 850hPa", "Omega 500hPa", "CAPE"]
VAR_LABELS = ["TCWV + 850 hPa wind", "MFC 850hPa", r"$\omega$ 500 hPa", "CAPE"]
CMAPS = ["BrBG", "BrBG", "RdBu_r", "RdBu_r"]
CBAR_LABELS = [
    "TCWV [kg/m" + chr(178) + "]",
    "MFC [\u00d710\u207b\u2077 s\u207b\u00b9]",
    "\u03c9 [Pa/s]",
    "CAPE [J/kg]",
]

# Fixed physical ranges (used as upper cap on symmetric colour scale)
# References: TCWV ~ Espinoza et al. (2020) tropical ENSO composites;
# MFC ~ typical tropical moisture flux convergence order of magnitude;
# Omega ~ Garreaud et al. (2009) omega ENSO composites;
# CAPE ~ Riemann-Campe et al. (2009) CAPE climatology.
FIXED_RANGES = {
    "TCWV+viento": 6.0,
    "MFC 850hPa": 4.0,
    "Omega 500hPa": 0.06,
    "CAPE": 250.0,
}

print("Cargando datos...")
df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"]); df["month"] = df["time"].dt.month
df["enso_phase"] = "Neutral"
df.loc[df["oni"] >= 0.5, "enso_phase"] = "El_Nino"
df.loc[df["oni"] <= -0.5, "enso_phase"] = "La_Nina"

import geopandas as gpd
andes_gdf = gpd.read_file(REGIONS_DIR / "region_andes.geojson")
orinoquia_gdf = gpd.read_file(REGIONS_DIR / "region_orinoquia.geojson")

# Load national coastline from Natural Earth (includes neighboring countries)
ne_path = DATA_RAW / "shapefiles" / "natural_earth" / "ne_10m_admin_0_countries.shp"
if ne_path.exists():
    world = gpd.read_file(ne_path)
    # Filter to South America + Central America countries in the map viewport
    sa_countries = world[world["CONTINENT"].isin(["South America", "North America"])]
    sa_countries = sa_countries.to_crs("EPSG:4326")
    # Separate Colombia for slightly thicker outline
    colombia_ne = sa_countries[sa_countries["NAME"] == "Colombia"]
    neighbors = sa_countries[sa_countries["NAME"] != "Colombia"]
else:
    colombia_ne = deptos.dissolve()
    neighbors = None

era5_plev = xr.open_dataset(DATA_RAW / "era5" / "era5_plev_colombia.nc")
cape_ds = xr.open_dataset(DATA_RAW / "era5" / "era5_cape_cin_colombia.nc")

tcwv_files = sorted((DATA_RAW / "era5").glob("era5_tcwv_*.nc"))
tcwv_ds = xr.concat([xr.open_dataset(f).drop_vars(["expver","number"], errors="ignore") for f in tcwv_files], dim="valid_time")
tcwv_ds = tcwv_ds.sortby("valid_time").rename({"valid_time": "time"})

lat_p, lon_p = era5_plev.latitude.values, era5_plev.longitude.values
lat_r, re = np.deg2rad(lat_p), 6371000
dlon = np.deg2rad(np.abs(lon_p[1]-lon_p[0])); dlat = np.deg2rad(np.abs(lat_p[1]-lat_p[0]))

def get_comp(da, season_months, phase):
    t = df[(df["month"].isin(season_months))&(df["enso_phase"]==phase)]["time"].values
    if len(t)==0: return None
    try: return da.sel(time=t, method="nearest").mean(dim="time")
    except: return None

def add_regions(ax):
    # Neighboring country borders (medium gray, visible over data, drawn on top)
    if neighbors is not None:
        neighbors.boundary.plot(ax=ax, color="#666666", linewidth=0.5, zorder=5)
    # Colombia outline (dark, thicker, on top)
    colombia_ne.boundary.plot(ax=ax, color="#111111", linewidth=0.9, zorder=6)
    # Andes (solid black, thicker, on top)
    andes_gdf.boundary.plot(ax=ax, color="black", linewidth=1.0, zorder=7)
    # Orinoquia (dashed black, thicker, on top)
    orinoquia_gdf.boundary.plot(ax=ax, color="black", linewidth=1.0, linestyle="--", zorder=7)
    # Region labels (on top)
    andes_pt = andes_gdf.geometry.iloc[0].representative_point()
    orin_pt = orinoquia_gdf.geometry.iloc[0].representative_point()
    ax.text(andes_pt.x + 0.5, andes_pt.y, 'A', fontsize=9, fontweight='bold',
            ha='left', va='center', color='black', zorder=8)
    ax.text(orin_pt.x + 0.5, orin_pt.y, 'O', fontsize=9, fontweight='bold',
            ha='left', va='center', color='black', zorder=8)

def plot_panel(ax, data, lon, lat, title, cmap, vmin, vmax):
    im = ax.pcolormesh(lon, lat, data, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    ax.set_xlim(-82,-66); ax.set_ylim(-5,14)
    ax.set_title(title, fontsize=9, fontweight="bold")
    add_regions(ax); ax.set_xticks([]); ax.set_yticks([])
    return im

# ============================================================
# FIGURA 10: 16 PANELES (4x4)
# ============================================================
print("Generando Figura 10 (16 paneles)...")
fig, axes = plt.subplots(4, 4, figsize=(12, 14))
plt.subplots_adjust(left=0.05, right=0.93, bottom=0.04, top=0.95, wspace=0.05, hspace=0.15)

# Precompute all data to find consistent color ranges
all_data = {v: {s: None for s in SEASONS} for v in VAR_NAMES}

for si, (sn, sm) in enumerate(SEASONS.items()):
    # Row 0: TCWV
    el_t = get_comp(tcwv_ds["tcwv"], sm, "El_Nino")
    la_t = get_comp(tcwv_ds["tcwv"], sm, "La_Nina")
    if el_t is not None and la_t is not None:
        all_data["TCWV+viento"][sn] = (el_t - la_t).values
        # Wind
        el_u = get_comp(era5_plev["u"].sel(pressure_level=850), sm, "El_Nino")
        la_u = get_comp(era5_plev["u"].sel(pressure_level=850), sm, "La_Nina")
        el_v = get_comp(era5_plev["v"].sel(pressure_level=850), sm, "El_Nino")
        la_v = get_comp(era5_plev["v"].sel(pressure_level=850), sm, "La_Nina")
        if all(x is not None for x in [el_u, la_u, el_v, la_v]):
            all_data["TCWV+viento"][f"{sn}_u"] = (el_u - la_u).values
            all_data["TCWV+viento"][f"{sn}_v"] = (el_v - la_v).values

    # Row 1: MFC
    el_t_mfc = df[(df["month"].isin(sm))&(df["enso_phase"]=="El_Nino")]["time"].values
    la_t_mfc = df[(df["month"].isin(sm))&(df["enso_phase"]=="La_Nina")]["time"].values
    if len(el_t_mfc)>0 and len(la_t_mfc)>0:
        for phase, times in [("el", el_t_mfc), ("la", la_t_mfc)]:
            q_ = era5_plev["q"].sel(pressure_level=850).sel(time=times,method="nearest").mean(dim="time").values
            u_ = era5_plev["u"].sel(pressure_level=850).sel(time=times,method="nearest").mean(dim="time").values
            v_ = era5_plev["v"].sel(pressure_level=850).sel(time=times,method="nearest").mean(dim="time").values
            qu, qv = q_*u_, q_*v_
            dqu = np.gradient(qu, dlon, axis=1) / (re * np.cos(lat_r)[:, np.newaxis])
            dqv = np.gradient(qv, dlat, axis=0) / re
            if phase == "el": mfc_el = -(dqu+dqv)
            else: mfc_la = -(dqu+dqv)
        all_data["MFC 850hPa"][sn] = (mfc_el - mfc_la) * 1e7

    # Row 2: Omega
    el_w = get_comp(era5_plev["w"].sel(pressure_level=500), sm, "El_Nino")
    la_w = get_comp(era5_plev["w"].sel(pressure_level=500), sm, "La_Nina")
    if el_w is not None and la_w is not None:
        all_data["Omega 500hPa"][sn] = (el_w - la_w).values

    # Row 3: CAPE
    el_c = get_comp(cape_ds["cape"], sm, "El_Nino")
    la_c = get_comp(cape_ds["cape"], sm, "La_Nina")
    if el_c is not None and la_c is not None:
        all_data["CAPE"][sn] = (el_c - la_c).values

# Compute global color ranges
global_vmin, global_vmax = {}, {}
for v in VAR_NAMES:
    vals = []
    for sn in SEASONS:
        d = all_data[v].get(sn)
        if d is not None: vals.append(d[np.isfinite(d)])
    if vals:
        vv = np.concatenate([a.ravel() for a in vals])
        lo = np.nanpercentile(vv, 2); hi = np.nanpercentile(vv, 98)
        pct_range = max(abs(lo), abs(hi))
        # Fixed physical ranges cap the colour scale to avoid outlier stretching
        fixed = FIXED_RANGES.get(v, pct_range)
        m = min(pct_range, fixed)
        global_vmin[v] = -m; global_vmax[v] = m

# Plot
tcwv_lon, tcwv_lat = tcwv_ds.longitude.values, tcwv_ds.latitude.values
cape_lon, cape_lat = cape_ds.longitude.values, cape_ds.latitude.values

for ri, (vname, cmap, clabel) in enumerate(zip(VAR_NAMES, CMAPS, CBAR_LABELS)):
    for ci, (sn, sm) in enumerate(SEASONS.items()):
        ax = axes[ri, ci]
        data = all_data[vname].get(sn)
        if data is None:
            ax.text(0.5,0.5,"No data",transform=ax.transAxes,ha="center",fontsize=9)
            ax.set_xlim(-82,-66); ax.set_ylim(-5,14); continue

        vm = max(abs(global_vmin[vname]), abs(global_vmax[vname]), 1e-6)

        if vname == "TCWV+viento":
            im = plot_panel(ax, data, tcwv_lon, tcwv_lat, sn, cmap, -vm, vm)
            uu = all_data[vname].get(f"{sn}_u")
            vv = all_data[vname].get(f"{sn}_v")
            if uu is not None:
                s = 5
                ax.quiver(lon_p[::s], lat_p[::s], uu[::s,::s], vv[::s,::s],
                          scale=30, width=0.004, color="black", alpha=0.65)
        elif vname == "CAPE":
            im = plot_panel(ax, data, cape_lon, cape_lat, sn, cmap, -vm, vm)
        else:
            im = plot_panel(ax, data, lon_p, lat_p, sn, cmap, -vm, vm)

        # Row label on first column
        if ci == 0:
            ax.set_ylabel(VAR_LABELS[ri], fontsize=10, fontweight="bold")

    # Colorbar per row
    cbar_ax = fig.add_axes([0.94, 0.74 - ri*0.235, 0.012, 0.19])
    cb = plt.colorbar(im, cax=cbar_ax)
    fmt = plt.matplotlib.ticker.ScalarFormatter(useMathText=False)
    fmt.set_powerlimits((-3, 4))
    fmt.set_scientific(False)
    fmt.set_useOffset(False)
    cb.ax.yaxis.set_major_formatter(fmt)
    cbar_ax.tick_params(labelsize=8)
    cbar_ax.set_ylabel(clabel, fontsize=9)

out_path = OUTDIR / "fig10_atmospheric_diagnostics_16panel"
fig.savefig(f"{out_path}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out_path}.svg", bbox_inches="tight")
fig.savefig(f"{out_path}.pdf", bbox_inches="tight")
plt.close(fig)
print("  Figura 10: OK")

# ============================================================
# FIGURA 11: ELEVATION-DEPENDENT ENSO SENSITIVITY
# ============================================================
print("Generando Figura 11 (scatter + bar chart)...")

spatial_topo = pd.read_csv(DATA_PROCESSED / "spatial_enso_topography_sensitivity.csv")
andes = spatial_topo[spatial_topo["region"] == "Andes"].copy()
print(f"  Andes pixels: {len(andes)}")

from scipy.stats import pearsonr
from scipy.ndimage import uniform_filter1d

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

# ============================================================
# Panel (a): Clean scatter + LOESS + 95% CI band
# ============================================================
r_vals = andes["r_oni"].values
elev_vals = andes["elevation_m"].values
mask = np.isfinite(r_vals) & np.isfinite(elev_vals)
r_vals, elev_vals = r_vals[mask], elev_vals[mask]

# Plot ENSO sensitivity as the response and elevation as the explanatory axis.
ax1.scatter(elev_vals, r_vals, s=6, alpha=0.35, color="#555555",
            edgecolors="none", rasterized=True)

# Equal-count elevation bins with bootstrap confidence intervals. This avoids
# implying pixel independence through a parametric regression and makes the
# low-elevation contrast/upper-elevation plateau directly visible.
np.random.seed(42)
quantile_edges = np.unique(np.quantile(elev_vals, np.linspace(0, 1, 16)))
centres, binned_mean, ci_lo, ci_hi = [], [], [], []
for lo, hi in zip(quantile_edges[:-1], quantile_edges[1:]):
    in_bin = (elev_vals >= lo) & (elev_vals <= hi if hi == quantile_edges[-1] else elev_vals < hi)
    vals = r_vals[in_bin]
    if len(vals) < 8:
        continue
    centres.append(float(np.mean(elev_vals[in_bin])))
    binned_mean.append(float(np.mean(vals)))
    boot = [np.mean(np.random.choice(vals, len(vals), replace=True)) for _ in range(500)]
    ci_lo.append(float(np.percentile(boot, 2.5)))
    ci_hi.append(float(np.percentile(boot, 97.5)))
centres = np.asarray(centres)
binned_mean = np.asarray(binned_mean)
ci_lo = np.asarray(ci_lo)
ci_hi = np.asarray(ci_hi)
ax1.plot(centres, binned_mean, "r-", linewidth=2.2, label="Binned mean")
ax1.fill_between(centres, ci_lo, ci_hi, color="red", alpha=0.12,
                 label="95% bootstrap CI")

ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
ax1.set_xlabel("Elevation (m)", fontsize=11)
ax1.set_ylabel("ONI-precipitation correlation (r)", fontsize=11)
ax1.set_title("(a) Pixel-level ENSO sensitivity vs. elevation", fontsize=11, fontweight="bold")
ax1.set_xlim(-50, 5000)
ax1.set_ylim(-0.45, 0.2)
ax1.grid(alpha=0.2)
ax1.text(0.02, 0.96, f"n = {len(r_vals)} coarsened grid cells", transform=ax1.transAxes,
         fontsize=9, va="top", ha="left", style="italic")

# ============================================================
# Panel (b): Grouped bar chart - seasonal correlation by band
# ============================================================
# Compute per-pixel seasonal correlations using CHIRPS anomaly data
df_reg = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df_reg["time"] = pd.to_datetime(df_reg["time"]); df_reg["month"] = df_reg["time"].dt.month
oni = df_reg["oni"].values

# Load CHIRPS anomaly grid to get per-pixel time series
chirps = xr.open_dataset(DATA_PROCESSED / "chirps_anomaly_colombia.nc")
chirps_lon = chirps.longitude.values
chirps_lat = chirps.latitude.values
precip = chirps["precip_anomaly"].values[:len(oni), :, :]  # truncate to match ONI length (543->542)

# Match CHIRPS grid to spatial topography pixels
bands = [(0,1000),(1000,2000),(2000,3000),(3000,6000)]
band_labels = ["<1000 m", "1000\u20132000 m", "2000\u20133000 m", ">3000 m"]
seasons = {"Annual": list(range(1,13)), "DJF": [12,1,2], "MAM": [3,4,5],
           "JJA": [6,7,8], "SON": [9,10,11]}
season_names = list(seasons.keys())
n_seasons = len(season_names)
n_bands = len(bands)

# Storage: band x season -> [correlations]
band_season_corrs = [[[] for _ in range(n_seasons)] for _ in range(n_bands)]

for i, row in andes.iterrows():
    lat_idx = np.argmin(np.abs(chirps_lat - row["lat"]))
    lon_idx = np.argmin(np.abs(chirps_lon - row["lon"]))
    ts = precip[:, lat_idx, lon_idx]
    valid = np.isfinite(ts) & np.isfinite(oni)
    if valid.sum() < 20:
        continue
    elev = row["elevation_m"]
    if np.isnan(elev):
        continue
    # Find elevation band
    for bi, (lo, hi) in enumerate(bands):
        if lo <= elev < hi:
            for si, (sn, sm) in enumerate(seasons.items()):
                s_mask = np.isin(df_reg["month"].values, sm) & valid
                if s_mask.sum() > 10:
                    r_s, _ = pearsonr(ts[s_mask], oni[s_mask])
                    if np.isfinite(r_s):
                        band_season_corrs[bi][si].append(r_s)
            break

# Compute means and bootstrap CI
means = np.zeros((n_bands, n_seasons))
ci_low = np.zeros((n_bands, n_seasons))
ci_high = np.zeros((n_bands, n_seasons))
sig = np.zeros((n_bands, n_seasons), dtype=bool)

for bi in range(n_bands):
    for si in range(n_seasons):
        vals = np.array(band_season_corrs[bi][si])
        if len(vals) > 5:
            means[bi, si] = np.mean(vals)
            # Bootstrap CI
            b_means = [np.mean(np.random.choice(vals, len(vals), replace=True)) for _ in range(500)]
            ci_low[bi, si] = np.percentile(b_means, 2.5)
            ci_high[bi, si] = np.percentile(b_means, 97.5)
            # Significance: CI does not cross zero
            sig[bi, si] = (ci_low[bi, si] * ci_high[bi, si]) > 0

# Plot grouped HORIZONTAL bars (elevation on y-axis to align with panel a)
y_pos = np.arange(n_bands)
height = 0.16
colors_season = ["#333333", "#E63946", "#457B9D", "#2A9D8F", "#E9C46A"]

for si in range(n_seasons):
    offset = (si - 2) * height
    bars = ax2.barh(y_pos + offset, means[:, si], height,
                    xerr=[means[:, si] - ci_low[:, si], ci_high[:, si] - means[:, si]],
                    color=colors_season[si], capsize=3, label=season_names[si],
                    edgecolor="white", linewidth=0.3)
    # Significance asterisks
    for bi in range(n_bands):
        if sig[bi, si]:
            h = means[bi, si]
            sign = 1 if h > 0 else -1
            ax2.text(h + sign * 0.02, y_pos[bi] + offset, "*",
                    ha="left" if h > 0 else "right", va="center",
                    fontsize=12, fontweight="bold")

ax2.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(band_labels, fontsize=10)
ax2.set_xlabel("ONI-precipitation correlation (r)", fontsize=11)
ax2.set_ylabel("Elevation band", fontsize=11)
ax2.set_title("(b) Seasonal ENSO sensitivity by elevation band", fontsize=11, fontweight="bold")
ax2.legend(fontsize=8, ncol=3, loc="lower left", frameon=True,
           facecolor="white", edgecolor="#cccccc")
ax2.set_xlim(-0.60, 0.05)
ax2.set_ylim(-0.6, n_bands - 0.6)
ax2.grid(axis="x", alpha=0.2)

fig.tight_layout()
out11 = OUTDIR / "fig11_elevation_enso_sensitivity"
fig.savefig(f"{out11}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out11}.svg", bbox_inches="tight")
fig.savefig(f"{out11}.pdf", bbox_inches="tight")
plt.close(fig)
chirps.close()
print("  Figura 11: OK")

# Clean up
era5_plev.close(); cape_ds.close()
for ds in [xr.open_dataset(f) for f in tcwv_files]: ds.close()
tcwv_ds.close()

print(f"\nFiguras finales en: {OUTDIR}")
for f in sorted(OUTDIR.glob("fig1*")):
    print(f"  {f.name} ({f.stat().st_size/1024:.0f} KB)")
print("G1 COMPLETADO")

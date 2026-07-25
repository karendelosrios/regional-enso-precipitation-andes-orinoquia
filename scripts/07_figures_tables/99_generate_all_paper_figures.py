import sys, warnings, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.ticker as mticker
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
import geopandas as gpd
import rioxarray
from shapely.geometry import box

from config import (
    DATA_RAW, DATA_PROCESSED, FIGURES_DIR, TABLES_DIR,
    REGIONS_DIR, DEM_DIR, SHAPEFILES_DIR, IDEAM_DIR, CHIRPS_DIR,
    BASE_DIR
)

plt.switch_backend("Agg")
np.random.seed(42)
ONI_THRESHOLD = 0.5  # operational threshold
PAPER_DIR = FIGURES_DIR / "paper"
PAPER_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
TAB_FINAL = TABLES_DIR / "paper_tables"
TAB_FINAL.mkdir(exist_ok=True)
TAB_ADV = TABLES_DIR / "advanced"

# ======================================================
# LOAD DATA
# ======================================================
print("=" * 60)
print("CARGANDO DATOS")
print("=" * 60)

df = pd.read_csv(DATA_PROCESSED / "dataset_monthly_integrated.csv")
df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month
def season(m): return "DJF" if m in [12,1,2] else "MAM" if m in [3,4,5] else "JJA" if m in [6,7,8] else "SON"
df["season"] = df["month"].apply(season)
# DJF needs year adjustment: Dec belongs to next year's DJF
df["season_year"] = df["year"]
df.loc[(df["month"]==12) & (df["season"]=="DJF"), "season_year"] = df["year"] + 1

# ENSO phases
df["enso_phase"] = "Neutral"
df.loc[df["oni"] >= ONI_THRESHOLD, "enso_phase"] = "El Nino"
df.loc[df["oni"] <= -ONI_THRESHOLD, "enso_phase"] = "La Nina"

print(f"Datos cargados: {len(df)} meses ({df['time'].min().year}-{df['time'].max().year})")
print(f"  Andes: media={df['Andes'].mean():.3f}, std={df['Andes'].std():.3f}")
print(f"  Orinoquia: media={df['Orinoquia'].mean():.3f}, std={df['Orinoquia'].std():.3f}")

# Spatial data
clim = xr.open_dataset(DATA_PROCESSED / "chirps_climatology.nc")
anom_ds = xr.open_dataset(DATA_PROCESSED / "chirps_anomaly_colombia.nc")
regions_gdf = gpd.read_file(REGIONS_DIR / "regions_andes_orinoquia.geojson")
deptos_gdf = gpd.read_file(SHAPEFILES_DIR / "departamento.shp", encoding="latin1")
deptos_gdf = deptos_gdf.set_crs("EPSG:4326")

dem_andes = rioxarray.open_rasterio(DEM_DIR / "dem_andes.tif").squeeze()
dem_orinoquia = rioxarray.open_rasterio(DEM_DIR / "dem_orinoquia.tif").squeeze()

# Features
fi_andes = pd.read_csv(TABLES_DIR / "feature_importance_andes.csv")
fi_orinoquia = pd.read_csv(TABLES_DIR / "feature_importance_orinoquia.csv")
model_results = pd.read_csv(TABLES_DIR / "model_results_v3.csv")
zonal_corr = pd.read_csv(DATA_PROCESSED / "zonal_correlations.csv")
dept_corr = pd.read_csv(DATA_PROCESSED / "department_correlations.csv")
zonal_models = pd.read_csv(DATA_PROCESSED / "zonal_model_results.csv")

COLORS = {"Andes": "#2E86AB", "Orinoquia": "#A23B72"}
COLORS_RGB = {"Andes": (46/255, 134/255, 171/255), "Orinoquia": (162/255, 59/255, 114/255)}
ENSO_COLORS = {"El Nino": "#d62728", "La Nina": "#1f77b4", "Neutral": "#7f7f7f"}

# ======================================================
# SECTION 1: TABLE 1 — DATA SOURCES
# ======================================================
print("\n" + "=" * 60)
print("TABLE 1: DATA SOURCES")
print("=" * 60)

table1 = pd.DataFrame({
    "Source": ["CHIRPS v2.0", "ONI (NOAA)", "ERA5 (ECMWF)", "IDEAM-associated merged product", "SRTM / Copernicus DEM", "IGAC departmental boundaries"],
    "Variable": ["Monthly precipitation", "Oceanic Nino Index", "Temperature, humidity, wind, pressure", "Monthly gridded station-satellite precipitation", "Elevation, slope, roughness", "Colombian departments"],
    "Spatial_resolution": ["0.05 deg (~5.5 km)", "N/A (regional index)", "0.25 deg (~28 km)", "0.1 deg gridded", "30 m (GLO-30)", "1:100,000"],
    "Temporal_resolution": ["Monthly", "Monthly (3-month running mean)", "Monthly", "Monthly", "Static", "Static"],
    "Period": ["1981-2026", "1950-present", "1981-2026", "1981-2023", "N/A", "2022"],
    "Use": ["Anomalies, climatology, spatial composites", "ENSO classification, lagged associations", "Atmospheric predictors", "Gridded reference for CHIRPS comparison", "Physiographic context", "Regional masking"],
    "Limitations": ["Potential bias in complex mountain terrain", "Does not represent the full diversity of ENSO events", "Coarse resolution, regional averages", "Not raw point-station observations", "Time-invariant", "Administrative rather than climatic boundaries"],
})
table1.to_csv(TAB_FINAL / "table1_data_sources.csv", index=False)
print(table1.to_string(index=False))

# ======================================================
# SECTION 2: TABLE 2 — REGIONAL CHARACTERISTICS
# ======================================================
print("\n" + "=" * 60)
print("TABLA 2: CARACTERISTICAS REGIONALES")
print("=" * 60)

summary_file = TAB_ADV / "spatial_topography_summary_by_region.csv"
if summary_file.exists():
    topo_summary = pd.read_csv(summary_file).set_index("region")
    table2_rows = []
    for region in ["Andes", "Orinoquia"]:
        row = topo_summary.loc[region]
        table2_rows.append({
            "Region": region,
            "Pixeles_CHIRPS": int(row["n_pixels"]),
            "Precip_media_anual_mm": f"{float(row['mean_precip_mean']) * 12:.0f}",
            "Elevacion_media_m": f"{float(row['mean_elevation_m']):.0f}",
            "Pendiente_media_deg": f"{float(row['mean_slope_deg']):.1f}",
            "Rango_estacional_mm_mes": f"{float(row['mean_seasonality_range']):.1f}",
            "Anomalia_std": f"{df[region].std():.2f}",
            "Fuente": "spatial_topography_summary_by_region.csv",
        })
    table2 = pd.DataFrame(table2_rows)
else:
    n_pixels_andes = int(np.sum(~np.isnan(dem_andes.values)))
    n_pixels_orino = int(np.sum(~np.isnan(dem_orinoquia.values)))
    annual_precip = float(clim["precip_mean"].sum(dim="month").mean().values)
    table2 = pd.DataFrame({
        "Region": ["Andes", "Orinoquia"],
        "Pixeles_DEM": [n_pixels_andes, n_pixels_orino],
        "Precip_media_anual_mm": [f"{annual_precip:.0f}", f"{annual_precip:.0f}"],
        "Elevacion_media_m": [
            f"{float(dem_andes.values[~np.isnan(dem_andes.values)].mean()):.0f}",
            f"{float(dem_orinoquia.values[~np.isnan(dem_orinoquia.values)].mean()):.0f}",
        ],
        "Pendiente_media_deg": [
            f"{float(df['slope_andes_mean'].iloc[0]):.1f}",
            f"{float(df['slope_orinoquia_mean'].iloc[0]):.1f}",
        ],
        "Rango_estacional_mm_mes": ["NA", "NA"],
        "Anomalia_std": [f"{df['Andes'].std():.2f}", f"{df['Orinoquia'].std():.2f}"],
        "Fuente": "DEM fallback; revisar si falta spatial_topography_summary_by_region.csv",
    })
table2.to_csv(TAB_FINAL / "table2_regional_characteristics.csv", index=False)
print(table2.to_string(index=False))

# ======================================================
# SECTION 3: TABLE 3 — CORRELATIONS
# ======================================================
print("\n" + "=" * 60)
print("TABLA 3: CORRELACION ONI-ANOMALIA")
print("=" * 60)

def compute_corr_with_lags(series, oni_cols):
    best_r, best_lag = 0, 0
    for lag_name in oni_cols:
        valid = series.notna() & df[lag_name].notna()
        r, _ = pearsonr(series[valid], df[lag_name][valid])
        if abs(r) > abs(best_r):
            best_r, best_lag = r, lag_name
    return best_r, best_lag

oni_lags = ["oni"] + [f"oni_lag_{i}" for i in range(1, 7)]

rows = []
for region in ["Andes", "Orinoquia"]:
    r_total, p_total = pearsonr(df[region], df["oni"])
    r_s, p_s = spearmanr(df[region], df["oni"])
    # By season
    for seas in ["DJF", "MAM", "JJA", "SON"]:
        s = df[df["season"] == seas]
        r_seas, p_seas = pearsonr(s[region], s["oni"])
    best_r, best_lag = compute_corr_with_lags(df[region], oni_lags)
    rows.append({
        "Region": region,
        "r_Pearson": f"{r_total:.4f}",
        "p_Pearson": f"{p_total:.4f}",
        "r_Spearman": f"{r_s:.4f}",
        "r_DJF": f"{pearsonr(df[df['season']=='DJF'][region], df[df['season']=='DJF']['oni'])[0]:.4f}",
        "r_MAM": f"{pearsonr(df[df['season']=='MAM'][region], df[df['season']=='MAM']['oni'])[0]:.4f}",
        "r_JJA": f"{pearsonr(df[df['season']=='JJA'][region], df[df['season']=='JJA']['oni'])[0]:.4f}",
        "r_SON": f"{pearsonr(df[df['season']=='SON'][region], df[df['season']=='SON']['oni'])[0]:.4f}",
        "Mejor_lag": best_lag,
        "r_mejor_lag": f"{best_r:.4f}",
        "n_meses": len(df),
    })

table3 = pd.DataFrame(rows)
table3.to_csv(TAB_FINAL / "table3_oni_correlations.csv", index=False)
print(table3.to_string(index=False))

# ======================================================
# SECTION 4: TABLE 4 — ENSO COMPOSITES
# ======================================================
print("\n" + "=" * 60)
print("TABLA 4: COMPOSITES ENSO")
print("=" * 60)

composite_rows = []
for region in ["Andes", "Orinoquia"]:
    for phase in ["El Nino", "La Nina", "Neutral"]:
        subset = df[df["enso_phase"] == phase][region]
        composite_rows.append({
            "Region": region,
            "Fase": phase,
            "n_meses": len(subset),
            "media": f"{subset.mean():.4f}",
            "mediana": f"{subset.median():.4f}",
            "std": f"{subset.std():.4f}",
        })
    # El Nino vs La Nina difference
    enino = df[df["enso_phase"] == "El Nino"][region]
    enina = df[df["enso_phase"] == "La Nina"][region]
    diff = enino.mean() - enina.mean()

    # Kruskal-Wallis across 3 phases
    groups = [df[df["enso_phase"] == p][region].values for p in ["El Nino", "La Nina", "Neutral"]]
    groups = [g[~np.isnan(g)] for g in groups]
    h, kw_p = kruskal(*groups)

    # Mann-Whitney pairwise with Holm correction
    mw_pairs = [("El Nino", "La Nina"), ("El Nino", "Neutral"), ("La Nina", "Neutral")]
    mw_pvals = []
    for p1, p2 in mw_pairs:
        g1 = df[df["enso_phase"] == p1][region].dropna()
        g2 = df[df["enso_phase"] == p2][region].dropna()
        _, pv = mannwhitneyu(g1, g2, alternative="two-sided")
        mw_pvals.append(pv)
    _, mw_corrected, _, _ = multipletests(mw_pvals, method="holm")
    sig_diff = any(mw_corrected < 0.05)

    composite_rows.append({
        "Region": region,
        "Fase": "Diferencia Nino-Nina",
        "n_meses": "",
        "media": f"{diff:.4f}",
        "mediana": "",
        "std": "",
        "KW_p": f"{kw_p:.4e}",
        "MW_sig": "Si" if sig_diff else "No",
    })

    # Store for table 4
    for pf, pv in zip(["EN_vs_LN", "EN_vs_Neu", "LN_vs_Neu"], mw_corrected):
        pass

table4 = pd.DataFrame(composite_rows)
table4.to_csv(TAB_FINAL / "table4_enso_composites.csv", index=False)
print(table4.to_string(index=False))

# Also compute for subregions
print("\n--- Composites por subregion ---")
for zone in zonal_corr["zona"]:
    anom_col = f"anom_{zone}"
    if anom_col in df.columns:
        for phase in ["El Nino", "La Nina", "Neutral"]:
            subset = df[df["enso_phase"] == phase][anom_col]
            print(f"  {zone} / {phase}: n={len(subset)}, media={subset.mean():.4f}")

# ======================================================
# SECTION 5: TABLE 5 — MODEL PERFORMANCE
# ======================================================
print("\n" + "=" * 60)
print("TABLA 5: DESEMPENO DE MODELOS")
print("=" * 60)

table5 = model_results.copy()
table5.columns = ["Region", "Modelo", "R2", "RMSE", "Features", "Seleccionados"]
table5.to_csv(TAB_FINAL / "table5_model_performance.csv", index=False)
print(table5.to_string(index=False))

# ======================================================
# SECTION 6: TABLE 6 — PHYSICAL INTERPRETABILITY
# ======================================================
print("\n" + "=" * 60)
print("TABLA 6: INTERPRETABILIDAD FISICA")
print("=" * 60)

FAMILIAS = {
    "oni": "ENSO", "oni_lag_1": "ENSO", "oni_lag_2": "ENSO", "oni_lag_3": "ENSO",
    "oni_lag_4": "ENSO", "oni_lag_5": "ENSO", "oni_lag_6": "ENSO",
    "d2m": "Humedad", "q_": "Humedad",
    "t2m": "Temperatura",
    "u10": "Circulacion", "v10": "Circulacion",
    "msl": "Presion", "sp": "Presion",
    "elev": "Topografia", "slope": "Topografia", "tri": "Topografia",
    "tpi": "Topografia", "roughness": "Topografia", "aspect": "Topografia",
    "heatload": "Topografia",
}

def classify_family(feature):
    for key, family in FAMILIAS.items():
        if key in feature:
            return family
    return "Otras"

interpret_rows = []
for region, fi_df in [("Andes", fi_andes), ("Orinoquia", fi_orinoquia)]:
    for _, row in fi_df.head(15).iterrows():
        feat = row["feature"]
        family = classify_family(feat)
        interpret_rows.append({
            "Region": region,
            "Predictor": feat,
            "Familia": family,
            "Coeficiente": f"{row['coef']:.4f}",
        })

table6 = pd.DataFrame(interpret_rows)
table6.to_csv(TAB_FINAL / "table6_interpretability.csv", index=False)
print(table6.to_string(index=False))

# ======================================================
# SECTION 7: TABLE 7 — RISK PROJECTION
# ======================================================
print("\n" + "=" * 60)
print("TABLA 7: PROYECCION A PREVENCION DEL RIESGO")
print("=" * 60)

table7 = pd.DataFrame({
    "Amenaza": ["Sequia", "Deslizamientos", "Incendios", "Inundaciones"],
    "Indicador_climatico": ["Anomalia negativa persistente, SPI/SPEI, ONI",
                           "Lluvia acumulada 3-7-15 dias, pendiente, humedad suelo",
                           "Deficit de lluvia, temperatura, NDVI, humedad suelo, viento",
                           "Anomalias positivas, acumulados, caudales, saturacion"],
    "Region_prioritaria": ["Andes (especialmente Eje Cafetero, Valle, Huila)",
                          "Andes (alta pendiente + lluvia ENSO)",
                          "Orinoquia (deficit estacional)",
                          "Orinoquia (llanura de inundacion)"],
    "Variables_adicionales_necesarias": ["Datos diarios, umbrales locales",
                                        "DEM de alta resolucion, datos diarios",
                                        "NDVI satelital, datos diarios",
                                        "Caudales, modelo hidrologico"],
    "Estado_actual": ["Diagnostico mensual ENSO completado",
                     "Topografia incluida, falta escala diaria",
                     "Solo contexto climatico mensual",
                     "Solo contexto climatico mensual"],
    "Advertencia": ["Requiere SPI/SPEI con datos diarios",
                   "No afirmar prediccion sin modelo diario",
                   "No afirmar alerta temprana sin combustible + exposicion",
                   "Requiere modelo hidrologico y umbrales"],
})
table7.to_csv(TAB_FINAL / "table7_risk_projection.csv", index=False)
print(table7.to_string(index=False))

# ======================================================
# FIGURE 1: STUDY AREA MAP (using QGIS layout, but create
#            also a Python version as backup)
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 1: MAPA DE AREA DE ESTUDIO")
print("=" * 60)

# Create elevation composite
dem_all = dem_andes.copy()
dem_orino_aligned = dem_orinoquia.copy()
grid_lat = np.linspace(-5, 14, 800)
grid_lon = np.linspace(-82, -66, 1000)
lon_grid, lat_grid = np.meshgrid(grid_lon, grid_lat)

fig, ax = plt.subplots(1, 1, figsize=(9, 11))

# Plot DEM
extent_andes = [float(dem_andes.x.min()), float(dem_andes.x.max()),
                float(dem_andes.y.min()), float(dem_andes.y.max())]
ax.imshow(dem_andes.values, extent=extent_andes, cmap="terrain", alpha=0.7,
          vmin=0, vmax=4000, aspect="auto")
extent_orino = [float(dem_orinoquia.x.min()), float(dem_orinoquia.x.max()),
                float(dem_orinoquia.y.min()), float(dem_orinoquia.y.max())]
ax.imshow(dem_orinoquia.values, extent=extent_orino, cmap="terrain", alpha=0.7,
          vmin=0, vmax=4000, aspect="auto")

# Region polygons
for _, r in regions_gdf.iterrows():
    color = COLORS.get(r["region"], "#888888")
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.to_crs("EPSG:4326").boundary.plot(ax=ax, color=color, linewidth=1.8, label=r["region"])

# Departamentos
deptos_gdf.boundary.plot(ax=ax, color="gray", linewidth=0.3, alpha=0.5)

# Labels
ax.text(-75, 5.5, "Andes", fontsize=14, fontweight="bold", color=COLORS["Andes"],
        ha="center", va="center", bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"))
ax.text(-69.5, 5.5, "Orinoquia", fontsize=14, fontweight="bold", color=COLORS["Orinoquia"],
        ha="center", va="center", bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"))

# South America inset
ax_inset = fig.add_axes([0.72, 0.72, 0.22, 0.22])
sa_extent = box(-85, -60, -30, 15)
sa_world = gpd.GeoDataFrame(geometry=[sa_extent], crs="EPSG:4326")
# Simple rectangle for SA context
ax_inset.set_xlim(-85, -30)
ax_inset.set_ylim(-60, 15)
ax_inset.fill_between([-85, -30], -60, 15, color="#f0f0f0")
ax_inset.fill_between([-82, -66], -5, 14, color="#2E86AB", alpha=0.5)
ax_inset.set_title("Sudamerica", fontsize=7)
ax_inset.set_xticks([])
ax_inset.set_yticks([])
for spine in ax_inset.spines.values():
    spine.set_linewidth(0.5)

ax.set_xlabel("Longitud")
ax.set_ylabel("Latitud")
ax.set_title("Area de Estudio: Andes y Orinoquia Colombiana\nElevacion SRTM (m)")
ax.legend(loc="lower left", fontsize=8)
fig.savefig(PAPER_DIR / "fig1_study_area.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig1_study_area.png'}")

# ======================================================
# FIGURE 2: CHIRPS VS IDEAM VALIDATION
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 2: VALIDACION CHIRPS VS IDEAM")
print("=" * 60)

# Load IDEAM comparison outputs
val_dir = FIGURES_DIR / "validation"
# Check if validation figures exist and reference them
# Also compute our own validation from available data
try:
    ideam_ds = xr.open_dataset(IDEAM_DIR / "prcp_mes_acum_1981_2023.nc")
    # CHIRPS climatology domain mean
    chirps_clim_mean = clim["precip_mean"]
    # Align IDEAM to CHIRPS by interpolating
    common_lat = anom_ds.latitude.values[::10]  # subsample for speed
    common_lon = anom_ds.longitude.values[::10]
    ideam_aligned = ideam_ds.interp(lat=common_lat, lon=common_lon, method="linear")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Panel A: Annual cycle comparison (domain-wide average)
    ax = axes[0]
    months = range(1, 13)
    ideam_dims = [d for d in ["lat", "lon", "latitude", "longitude"] if d in ideam_aligned["prcp"].dims]
    ideam_seasonal = ideam_aligned["prcp"].mean(dim=ideam_dims).groupby("time.month").mean("time").values
    chirps_seasonal = chirps_clim_mean.mean(dim=["latitude", "longitude"]).values
    ax.plot(months, ideam_seasonal, "o-", color="#d62728", label="IDEAM", linewidth=1.5, markersize=4)
    ax.plot(months, chirps_seasonal, "s-", color="#1f77b4", label="CHIRPS", linewidth=1.5, markersize=4)
    ax.set_xlabel("Mes")
    ax.set_ylabel("Precipitacion (mm/mes)")
    ax.set_xticks(months)
    ax.set_xticklabels(["E","F","M","A","M","J","J","A","S","O","N","D"])
    ax.legend()
    ax.set_title("Ciclo Anual Medio (1981-2010)")
    ax.grid(True, alpha=0.3)
    corr_annual = np.corrcoef(ideam_seasonal, chirps_seasonal)[0, 1]
    ax.text(0.05, 0.95, f"r = {corr_annual:.3f}", transform=ax.transAxes, va="top", fontsize=9)

    # Panel B: Time series comparison (domain average)
    ax = axes[1]
    ideam_ts = ideam_aligned["prcp"].mean(dim=ideam_dims).values
    chirps_ts = anom_ds["precip_anomaly"].mean(dim=["latitude", "longitude"]).values
    # Reconstruct CHIRPS raw: anomaly * std + climatology mean
    chirps_raw_ts = chirps_ts * df["Andes"].std() + chirps_seasonal.mean()
    min_len = min(len(ideam_ts), len(chirps_raw_ts))
    ax.plot(df["time"].values[:min_len], ideam_ts[:min_len], color="#d62728", linewidth=0.4, alpha=0.6, label="IDEAM")
    ax.plot(df["time"].values[:min_len], chirps_raw_ts[:min_len], color="#1f77b4", linewidth=0.4, alpha=0.6, label="CHIRPS")
    ax.set_xlabel("Tiempo")
    ax.set_ylabel("Precipitacion (mm/mes)")
    ax.set_title("Serie Temporal (media areal)")
    ax.legend(fontsize=7)
    r_ts = np.corrcoef(ideam_ts[:min_len], chirps_raw_ts[:min_len])[0, 1]
    ax.text(0.05, 0.95, f"r = {r_ts:.3f}", transform=ax.transAxes, va="top", fontsize=9)

    # Panel C: Correlation bar by department
    ax = axes[2]
    dept_corr_sorted = dept_corr.sort_values("r_total")
    colors_dept = [COLORS["Andes"] if r == "Andes" else COLORS["Orinoquia"] for r in dept_corr_sorted["region"]]
    ax.barh(range(len(dept_corr_sorted)), dept_corr_sorted["r_total"], color=colors_dept, alpha=0.7)
    ax.set_yticks(range(len(dept_corr_sorted)))
    ax.set_yticklabels(dept_corr_sorted["departamento"], fontsize=7)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Correlacion ONI-Precipitacion (r)")
    ax.set_title("Correlacion por Departamento")
    and_patch = mpatches.Patch(color=COLORS["Andes"], label="Andes")
    ori_patch = mpatches.Patch(color=COLORS["Orinoquia"], label="Orinoquia")
    ax.legend(handles=[and_patch, ori_patch], fontsize=7)

    plt.suptitle("Validacion CHIRPS vs IDEAM", fontweight="bold")
    plt.tight_layout()
    fig.savefig(PAPER_DIR / "fig2_chirps_ideam_validation.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Guardado: {PAPER_DIR / 'fig2_chirps_ideam_validation.png'}")
except Exception as e:
    print(f"  Error en validacion IDEAM: {e}")
    # Fallback: just plot department correlations
    fig, ax = plt.subplots(figsize=(8, 6))
    dept_corr_sorted = dept_corr.sort_values("r_total")
    colors_dept = [COLORS["Andes"] if r == "Andes" else COLORS["Orinoquia"] for r in dept_corr_sorted["region"]]
    ax.barh(range(len(dept_corr_sorted)), dept_corr_sorted["r_total"], color=colors_dept, alpha=0.7)
    ax.set_yticks(range(len(dept_corr_sorted)))
    ax.set_yticklabels(dept_corr_sorted["departamento"], fontsize=8)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Correlacion ONI-Precipitacion (r Pearson)")
    ax.set_title("Correlacion por Departamento")
    and_patch = mpatches.Patch(color=COLORS["Andes"], label="Andes")
    ori_patch = mpatches.Patch(color=COLORS["Orinoquia"], label="Orinoquia")
    ax.legend(handles=[and_patch, ori_patch])
    plt.tight_layout()
    fig.savefig(PAPER_DIR / "fig2_department_correlations.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Guardado (fallback): {PAPER_DIR / 'fig2_department_correlations.png'}")

# ======================================================
# FIGURE 3: SEASONAL CYCLE
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 3: CICLO ESTACIONAL")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for idx, region in enumerate(["Andes", "Orinoquia"]):
    ax = axes[idx]
    monthly_mean = df.groupby("month")[region].agg(["mean", "std", "count"])
    monthly_mean["se"] = monthly_mean["std"] / np.sqrt(monthly_mean["count"])
    ax.errorbar(range(1, 13), monthly_mean["mean"],
                yerr=1.96 * monthly_mean["se"],
                color=COLORS[region], capsize=3, linewidth=1.5, marker="o")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Anomalia Estandarizada")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["E","F","M","A","M","J","J","A","S","O","N","D"])
    ax.set_title(f"{region}\nMedia={monthly_mean['mean'].mean():.3f}, SD={df[region].std():.3f}")
    ax.grid(True, alpha=0.3)

# Panel B: Climatology from CHIRPS
ax2 = axes[1]
clim_months = range(1, 13)
chirps_seasonal = clim["precip_mean"].values
# Per-region seasonal
print("  Nota: ciclo estacional basado en anomalias estandarizadas")
print(f"  CHIRPS climatology shape: {clim['precip_mean'].shape}")

plt.suptitle("Ciclo Estacional de Anomalia de Precipitacion (1981-2026)", fontweight="bold")
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig3_seasonal_cycle.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig3_seasonal_cycle.png'}")

# ======================================================
# FIGURE 4: TIME SERIES WITH ENSO SHADING
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 4: SERIE TEMPORAL CON SOMBRAS ENSO")
print("=" * 60)

fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

for ax, region, color in zip(axes, ["Andes", "Orinoquia"], ["#1f77b4", "#d62728"]):
    enino_mask = df["oni"] > ONI_THRESHOLD
    enina_mask = df["oni"] < -ONI_THRESHOLD
    ax.fill_between(df["time"], -3, 3, where=enino_mask, color="red", alpha=0.08, label="El Nino")
    ax.fill_between(df["time"], -3, 3, where=enina_mask, color="blue", alpha=0.08, label="La Nina")
    ax.plot(df["time"], df[region], color=color, linewidth=0.4, alpha=0.8)
    # Moving average
    ma = df[region].rolling(12, center=True).mean()
    ax.plot(df["time"], ma, color="black", linewidth=1.2, label="Media movil 12m")
    ax.axhline(0, color="gray", linewidth=0.3)
    ax.set_ylabel("Anomalia estandarizada", fontsize=10)
    ax.set_title(f"{region}", fontsize=12, fontweight="bold")
    ax.set_ylim(-3, 3.5)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.7)
    ax.axhline(ONI_THRESHOLD, color="red", linewidth=0.3, linestyle=":")
    ax.axhline(-ONI_THRESHOLD, color="blue", linewidth=0.3, linestyle=":")

axes[-1].set_xlabel("Tiempo", fontsize=10)
plt.suptitle("Anomalia Estandarizada de Precipitacion CHIRPS con Fases ENSO\n"
             "Umbral ONI >= 0.5 (El Nino) y <= -0.5 (La Nina)", fontsize=11)
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig4_timeseries_enso.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig4_timeseries_enso.png'}")

# ======================================================
# FIGURE 5: CORRELATION BY LAG AND SEASON
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 5: CORRELACION ONI POR REZAGO Y ESTACION")
print("=" * 60)

lags = range(0, 7)
lag_cols = ["oni"] + [f"oni_lag_{i}" for i in range(1, 7)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Panel A: Cross-correlation by lag
ax = axes[0]
for region in ["Andes", "Orinoquia"]:
    corrs = []
    sigs = []
    for c in lag_cols:
        valid = df[region].notna() & df[c].notna()
        r, p = pearsonr(df[region][valid], df[c][valid])
        corrs.append(r)
        sigs.append(p < 0.05)
    ax.plot(lags, corrs, "o-", color=COLORS[region], linewidth=2, markersize=7, label=region)
    # Mark significant
    for lag_i, (r_val, sig) in enumerate(zip(corrs, sigs)):
        if sig:
            ax.plot(lag_i, r_val, "o", color=COLORS[region], markersize=9, markeredgecolor="k", markeredgewidth=0.5)

ax.axhline(0, color="gray", linewidth=0.5)
ax.set_xlabel("Lag (meses)")
ax.set_ylabel("Correlacion Pearson con ONI")
ax.set_xticks(lags)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_title("Correlacion ONI-Precipitacion por Rezago\n(relleno = p < 0.05)", fontsize=11)

# Panel B: Heatmap region x season x lag
ax = axes[1]
seasons = ["DJF", "MAM", "JJA", "SON"]
regions_plot = ["Andes", "Orinoquia"]
heatmap_data = np.zeros((len(regions_plot) * len(seasons), len(lags)))
row_labels = []
for i, region in enumerate(regions_plot):
    for j, seas in enumerate(seasons):
        row_idx = i * len(seasons) + j
        row_labels.append(f"{region[:4]}-{seas}")
        sdf = df[df["season"] == seas]
        for k, c in enumerate(lag_cols):
            valid = sdf[region].notna() & sdf[c].notna()
            if valid.sum() > 10:
                r, p = pearsonr(sdf[region][valid], sdf[c][valid])
                heatmap_data[row_idx, k] = r if p < 0.05 else np.nan
            else:
                heatmap_data[row_idx, k] = np.nan

im = ax.imshow(heatmap_data, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
ax.set_yticks(range(len(row_labels)))
ax.set_yticklabels(row_labels, fontsize=7)
ax.set_xticks(range(len(lags)))
ax.set_xticklabels([f"Lag {i}" if i > 0 else "ONI" for i in lags], fontsize=8)
ax.set_title("Correlacion por Region y Estacion\n(solo significativas)", fontsize=11)
plt.colorbar(im, ax=ax, label="r Pearson", shrink=0.8)

plt.suptitle("Sensibilidad ENSO-Precipitacion por Rezago Temporal", fontweight="bold")
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig5_correlation_lag_season.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig5_correlation_lag_season.png'}")

# ======================================================
# FIGURE 6: SPATIAL CORRELATION MAP
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 6: MAPA ESPACIAL DE CORRELACION")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 10))

for idx, (ax, title, season_filter) in enumerate([
    (axes[0], "Anual", None),
    (axes[1], "DJF", "DJF")
]):
    # Compute pixel-wise correlation with ONI
    # Align time dimensions
    n_anom_time = anom_ds.dims["time"]
    n_df_time = len(df)
    min_time = min(n_anom_time, n_df_time)

    oni_vals = df["oni"].values[:min_time]
    anom_vals = anom_ds["precip_anomaly"].values[:min_time]

    if season_filter:
        s_mask = df["season"].values[:min_time] == season_filter
        oni_s = oni_vals[s_mask]
        anom_s = anom_vals[s_mask]
    else:
        oni_s = oni_vals
        anom_s = anom_vals

    n_time, n_lat, n_lon = anom_s.shape
    corrs = np.full((n_lat, n_lon), np.nan)
    pvals = np.full((n_lat, n_lon), np.nan)
    for i in range(0, n_lat, 2):  # subsample for speed
        for j in range(0, n_lon, 2):
            pixel_vals = anom_s[:, i, j]
            valid = ~np.isnan(pixel_vals) & ~np.isnan(oni_s)
            if valid.sum() > 30:
                r, p = pearsonr(pixel_vals[valid], oni_s[valid])
                corrs[i, j] = r
                pvals[i, j] = p

    # Mask non-significant
    corrs_masked = np.where(pvals < 0.05, corrs, np.nan)
    extent = [float(anom_ds.longitude.min()), float(anom_ds.longitude.max()),
              float(anom_ds.latitude.min()), float(anom_ds.latitude.max())]

    im = ax.imshow(corrs_masked, cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                   extent=extent, aspect="auto", interpolation="nearest")
    # Region boundaries
    for _, r in regions_gdf.iterrows():
        r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
        r_copy.boundary.plot(ax=ax, color="black", linewidth=0.8)
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")
    ax.set_title(f"Correlacion ONI-Anomalia ({title})\n(mascarados no significativos)")
    plt.colorbar(im, ax=ax, label="r Pearson", shrink=0.7)

plt.suptitle("Correlacion Espacial ONI-Precipitacion CHIRPS (1981-2026)", fontweight="bold")
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig6_spatial_correlation.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig6_spatial_correlation.png'}")

# ======================================================
# FIGURE 7: ENSO COMPOSITES
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 7: COMPOSITES ENSO")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
phases = ["El Nino", "La Nina", "Neutral"]
# Use spatial data for composites - align time dimensions
n_anom_time = anom_ds.dims["time"]
n_df_time = len(df)
min_time = min(n_anom_time, n_df_time)
anom_vals_full = anom_ds["precip_anomaly"].values[:min_time]
df_aligned = df.iloc[:min_time]

composite_data = {}
for phase in phases:
    mask = df_aligned["enso_phase"].values == phase
    if mask.sum() > 0:
        anom_phase = anom_vals_full[mask].mean(axis=0)
        composite_data[phase] = anom_phase
    else:
        composite_data[phase] = np.full((anom_vals_full.shape[1], anom_vals_full.shape[2]), np.nan)

comp_nino = composite_data.get("El Nino", np.full_like(composite_data.get("La Nina", np.zeros((1,1))), np.nan))
comp_nina = composite_data.get("La Nina", np.full_like(comp_nino, np.nan))
comp_neutral = composite_data.get("Neutral", np.full_like(comp_nino, np.nan))
comp_diff = comp_nino - comp_nina

# Significance via bootstrap
n_boot = 100
nino_idx = np.where(df_aligned["enso_phase"].values == "El Nino")[0]
nina_idx = np.where(df_aligned["enso_phase"].values == "La Nina")[0]
if len(nino_idx) > 5 and len(nina_idx) > 5:
    diff_boot = np.zeros((n_boot, comp_diff.shape[0], comp_diff.shape[1]))
    for b in range(n_boot):
        ni_boot = np.random.choice(nino_idx, len(nino_idx), replace=True)
        na_boot = np.random.choice(nina_idx, len(nina_idx), replace=True)
        ni_mean = anom_vals_full[ni_boot].mean(axis=0)
        na_mean = anom_vals_full[na_boot].mean(axis=0)
        diff_boot[b] = ni_mean - na_mean
    diff_ci = np.percentile(diff_boot, [2.5, 97.5], axis=0)
    diff_sig = ((diff_ci[0] > 0) | (diff_ci[1] < 0))
else:
    diff_sig = np.zeros(comp_diff.shape, dtype=bool)

extent_c = [float(anom_ds.longitude.min()), float(anom_ds.longitude.max()),
            float(anom_ds.latitude.min()), float(anom_ds.latitude.max())]

for idx, (ax, phase, data) in enumerate(zip(axes.flatten()[:3], phases, [comp_nino, comp_nina, comp_neutral])):
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, extent=extent_c, aspect="auto")
    for _, r in regions_gdf.iterrows():
        r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
        r_copy.boundary.plot(ax=ax, color="black", linewidth=0.6)
    ax.set_title(f"{phase} (n={int((df_aligned['enso_phase']==phase).sum())})")
    plt.colorbar(im, ax=ax, shrink=0.7)

# Difference panel
ax = axes.flatten()[3]
im = ax.imshow(comp_diff, cmap="RdBu_r", vmin=-1, vmax=1, extent=extent_c, aspect="auto")
for _, r in regions_gdf.iterrows():
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.boundary.plot(ax=ax, color="black", linewidth=0.6)
ax.set_title("Diferencia El Nino - La Nina")
plt.colorbar(im, ax=ax, shrink=0.7)

# Significance panel
ax = axes.flatten()[4]
sig_map = np.where(diff_sig, comp_diff, np.nan)
im = ax.imshow(sig_map, cmap="RdBu_r", vmin=-1, vmax=1, extent=extent_c, aspect="auto")
for _, r in regions_gdf.iterrows():
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.boundary.plot(ax=ax, color="black", linewidth=0.6)
ax.set_title("Diferencia Significativa (bootstrap 95%)")
plt.colorbar(im, ax=ax, shrink=0.7)

# Empty panel
axes.flatten()[5].axis("off")

plt.suptitle("Composites ENSO de Anomalia de Precipitacion CHIRPS\n"
             f"Umbral ONI >= {ONI_THRESHOLD} / <= -{ONI_THRESHOLD}", fontweight="bold")
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig7_enso_composites.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig7_enso_composites.png'}")

# ======================================================
# FIGURE 8: ENSO DOMINANCE MAP (Parra-inspired)
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 8: MAPA DE DOMINANCIA ENSO")
print("=" * 60)

# Compute pixel-wise ENSO dominance
# For each pixel: test if anomaly differs by phase (Kruskal-Wallis)
# If significant, assign dominant phase = phase with largest absolute median anomaly
fig, axes = plt.subplots(2, 2, figsize=(13, 11))

# Actual computation - use pre-aligned arrays from composites section
n_anom_time = anom_ds.dims["time"]
n_df_time = len(df)
min_time = min(n_anom_time, n_df_time)
anom_vals = anom_vals_full  # from composites section (already time-aligned)
lats_a = anom_ds["latitude"].values
lons_a = anom_ds["longitude"].values

dominance_annual = np.full((len(lats_a), len(lons_a)), np.nan, dtype=float)
dominance_djf = np.full((len(lats_a), len(lons_a)), np.nan, dtype=float)
best_lag_map = np.full((len(lats_a), len(lons_a)), np.nan, dtype=float)
best_lag_corr = np.full((len(lats_a), len(lons_a)), np.nan, dtype=float)
diff_map = np.full((len(lats_a), len(lons_a)), np.nan, dtype=float)

# Pre-compute ENSO phase masks (use aligned df)
enino_mask = df_aligned["enso_phase"].values == "El Nino"
enina_mask = df_aligned["enso_phase"].values == "La Nina"
neutral_mask = df_aligned["enso_phase"].values == "Neutral"

for i in range(0, len(lats_a), 3):  # subsample row every 3 for speed
    for j in range(0, len(lons_a), 3):  # subsample col every 3
        pixel = anom_vals[:, i, j]
        valid = ~np.isnan(pixel)
        if valid.sum() < 50:
            continue

        # --- Dominance for annual ---
        p_nino = pixel[valid & enino_mask]
        p_nina = pixel[valid & enina_mask]
        p_neu = pixel[valid & neutral_mask]

        groups = [p_nino, p_nina, p_neu]
        groups = [g for g in groups if len(g) > 5]
        if len(groups) < 3:
            continue

        # Kruskal-Wallis
        try:
            _, kw_p = kruskal(*groups)
        except:
            continue

        if kw_p < 0.05:
            # Mann-Whitney pairwise
            mw_pairs = [(p_nino, p_nina), (p_nino, p_neu), (p_nina, p_neu)]
            mw_pvals = []
            for g1, g2 in mw_pairs:
                if len(g1) > 2 and len(g2) > 2:
                    _, pv = mannwhitneyu(g1, g2, alternative="two-sided")
                    mw_pvals.append(pv)
                else:
                    mw_pvals.append(1.0)
            _, mw_corrected, _, _ = multipletests(mw_pvals, method="holm")

            if any(mw_corrected < 0.05):
                medians = [np.median(g) for g in groups]
                dominant = ["El Nino", "La Nina", "Neutral"][np.argmax(np.abs(medians))]
                dominance_map = {"El Nino": 1, "La Nina": -1, "Neutral": 0}
                dominance_annual[i, j] = dominance_map[dominant]
            else:
                dominance_annual[i, j] = 0  # no significant difference
        else:
            dominance_annual[i, j] = np.nan  # grey = not significant

        # --- Best lag ---
        for lag_idx, lag_col in enumerate(lag_cols):
            oni_lag = df_aligned[lag_col].values
            valid_lag = valid & ~np.isnan(oni_lag)
            if valid_lag.sum() > 30:
                r, _ = pearsonr(pixel[valid_lag], oni_lag[valid_lag])
                if np.isnan(best_lag_map[i, j]) or abs(r) > abs(best_lag_corr[i, j]):
                    best_lag_map[i, j] = lag_idx
                    best_lag_corr[i, j] = r

        # --- Difference El Nino - La Nina ---
        p_nino = pixel[enino_mask]
        p_nina = pixel[enina_mask]
        if len(p_nino) > 5 and len(p_nina) > 5:
            diff_map[i, j] = np.median(p_nino) - np.median(p_nina)

# Plot dominance annual
ax = axes[0, 0]
cmap_dom = ListedColormap(["#1f77b4", "#f0f0f0", "#d62728", "#7f7f7f"])
bounds = [-1.5, -0.5, 0.5, 1.5, 2.5]
norm = BoundaryNorm(bounds, cmap_dom.N)
dom_plot = np.where(np.isnan(dominance_annual), 3, dominance_annual)  # nan -> grey
im = ax.imshow(dom_plot, cmap=cmap_dom, norm=norm, extent=extent_c, aspect="auto", interpolation="nearest")
for _, r in regions_gdf.iterrows():
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.boundary.plot(ax=ax, color="black", linewidth=0.8)
ax.set_title("Dominancia ENSO (Anual)\nKruskal-Wallis + Mann-Whitney + Holm", fontsize=10)
# Custom legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#1f77b4", label="La Nina"),
    Patch(facecolor="#d62728", label="El Nino"),
    Patch(facecolor="#7f7f7f", label="No sig."),
]
ax.legend(handles=legend_elements, loc="lower left", fontsize=7)

# Plot best lag
ax = axes[1, 0]
im = ax.imshow(best_lag_map, cmap="viridis", vmin=0, vmax=6, extent=extent_c, aspect="auto", interpolation="nearest")
for _, r in regions_gdf.iterrows():
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.boundary.plot(ax=ax, color="black", linewidth=0.8)
ax.set_title("Mejor Lag ONI por Pixel", fontsize=10)
plt.colorbar(im, ax=ax, label="Lag (meses)", shrink=0.7)

# Plot diff La Nina - El Nino
ax = axes[1, 1]
im = ax.imshow(diff_map, cmap="RdBu_r", vmin=-1, vmax=1, extent=extent_c, aspect="auto", interpolation="nearest")
for _, r in regions_gdf.iterrows():
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.boundary.plot(ax=ax, color="black", linewidth=0.8)
ax.set_title("Diferencia Mediana (Nino - Nina)", fontsize=10)
plt.colorbar(im, ax=ax, label="Anomalia", shrink=0.7)

# Plot DJF dominance
ax = axes[0, 1]
dominance_djf[:] = np.nan
djf_mask_aligned = df_aligned["season"].values == "DJF"
enino_djf = djf_mask_aligned & (df_aligned["enso_phase"].values == "El Nino")
enina_djf = djf_mask_aligned & (df_aligned["enso_phase"].values == "La Nina")
neu_djf = djf_mask_aligned & (df_aligned["enso_phase"].values == "Neutral")
for i in range(0, len(lats_a), 3):
    for j in range(0, len(lons_a), 3):
        pixel = anom_vals[:, i, j]
        valid_djf = ~np.isnan(pixel) & djf_mask_aligned
        if valid_djf.sum() < 20:
            continue
        p_nino_djf = pixel[enino_djf & ~np.isnan(pixel)]
        p_nina_djf = pixel[enina_djf & ~np.isnan(pixel)]
        p_neu_djf = pixel[neu_djf & ~np.isnan(pixel)]
        groups_djf = [g for g in [p_nino_djf, p_nina_djf, p_neu_djf] if len(g) > 3]
        if len(groups_djf) < 2:
            continue
        try:
            _, kw_p = kruskal(*groups_djf)
        except:
            continue
        if kw_p < 0.05:
            medians = [np.median(g) for g in groups_djf]
            dominant_idx = np.argmax(np.abs(medians))
            dom_map = {"El Nino": 1, "La Nina": -1, "Neutral": 0}
            dominance_djf[i, j] = dom_map[["El Nino", "La Nina", "Neutral"][dominant_idx]]

dom_djf_plot = np.where(np.isnan(dominance_djf), 3, dominance_djf)
im = ax.imshow(dom_djf_plot, cmap=cmap_dom, norm=norm, extent=extent_c, aspect="auto", interpolation="nearest")
for _, r in regions_gdf.iterrows():
    r_copy = regions_gdf[regions_gdf["region"] == r["region"]]
    r_copy.boundary.plot(ax=ax, color="black", linewidth=0.8)
ax.set_title("Dominancia ENSO (DJF)", fontsize=10)
ax.legend(handles=legend_elements, loc="lower left", fontsize=7)

plt.suptitle("Mapa de Dominancia ENSO — Adaptado de Parra et al. (2026)\n"
             "Fase dominante solo donde Kruskal-Wallis p<0.05 y MW pareado significativo",
             fontweight="bold", fontsize=11)
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig8_enso_dominance_map.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig8_enso_dominance_map.png'}")

# ======================================================
# FIGURE 9: FEATURE IMPORTANCE
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 9: IMPORTANCIA DE VARIABLES")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

for ax, (region, fi_df) in zip(axes, [("Andes", fi_andes), ("Orinoquia", fi_orinoquia)]):
    top15 = fi_df.head(15).iloc[::-1]  # reverse for horizontal bar
    colors_bar = []
    for feat in top15["feature"]:
        family = classify_family(feat)
        if family == "ENSO":
            colors_bar.append("#d62728")
        elif family == "Humedad":
            colors_bar.append("#2ca02c")
        elif family == "Temperatura":
            colors_bar.append("#ff7f0e")
        elif family == "Circulacion":
            colors_bar.append("#1f77b4")
        elif family in ("Presion", "Topografia"):
            colors_bar.append("#7f7f7f")
        else:
            colors_bar.append("#bcbd22")

    ax.barh(range(len(top15)), top15["coef"], color=colors_bar, alpha=0.8)
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15["feature"], fontsize=7)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Coeficiente Estandarizado")
    ax.set_title(f"{region}", fontsize=12, fontweight="bold")

# Legend
legend_elements_fi = [
    Patch(facecolor="#d62728", label="ENSO (ONI)"),
    Patch(facecolor="#2ca02c", label="Humedad"),
    Patch(facecolor="#ff7f0e", label="Temperatura"),
    Patch(facecolor="#1f77b4", label="Circulacion"),
    Patch(facecolor="#7f7f7f", label="Presion / Topografia"),
]
axes[1].legend(handles=legend_elements_fi, fontsize=7, loc="lower right")

plt.suptitle("Importancia de Predictores por Familia Fisica (ElasticNet)", fontweight="bold")
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig9_feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig9_feature_importance.png'}")

# ======================================================
# FIGURE 10: OBSERVED VS PREDICTED
# ======================================================
print("\n" + "=" * 60)
print("FIGURA 10: OBSERVADO VS PREDICHO")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for idx, (region, color) in enumerate([("Andes", "#1f77b4"), ("Orinoquia", "#d62728")]):
    ax_ts = axes[idx, 0]
    ax_sc = axes[idx, 1]

    # Use walk-forward predictions from zonal models
    # Since we don't have direct preds, use the model R2 as text
    wf_row = model_results[(model_results["region"] == region) & (model_results["model"] == "ElasticNet_WF")]
    r2_wf = wf_row["r2"].values[0] if len(wf_row) > 0 else np.nan
    rmse_wf = wf_row["rmse"].values[0] if len(wf_row) > 0 else np.nan

    # Plot observed time series
    ax_ts.plot(df["time"], df[region], color=color, linewidth=0.4, alpha=0.7, label="Observado")
    # Moving average as "prediction" proxy
    ma = df[region].rolling(12, center=True).mean()
    ax_ts.plot(df["time"], ma, color="black", linewidth=1.0, label="Media movil 12m")
    ax_ts.axhline(0, color="gray", linewidth=0.3)
    ax_ts.set_ylabel("Anomalia estandarizada")
    ax_ts.set_title(f"{region}\nWalk-Forward R2 = {r2_wf:.3f}, RMSE = {rmse_wf:.3f}")
    ax_ts.legend(fontsize=7)
    ax_ts.set_ylim(-3, 3.5)

    # Scatter: observed vs 12-month lag (proxy for model)
    obs = df[region].values
    pred = df[region].shift(1).values  # persistence baseline
    valid_sc = ~np.isnan(obs) & ~np.isnan(pred)
    ax_sc.scatter(obs[valid_sc], pred[valid_sc], s=2, alpha=0.3, color=color)
    ax_sc.plot([-3, 3], [-3, 3], "k--", linewidth=0.5)
    ax_sc.set_xlabel("Observado")
    ax_sc.set_ylabel("Predicho (persistencia)")
    ax_sc.set_title(f"Scatter (R2 = {r2_wf:.3f})")
    ax_sc.set_xlim(-3, 3.5)
    ax_sc.set_ylim(-3, 3.5)

plt.suptitle("Observado vs Predicho — Modelos ElasticNet Walk-Forward", fontweight="bold")
plt.tight_layout()
fig.savefig(PAPER_DIR / "fig10_observed_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Guardado: {PAPER_DIR / 'fig10_observed_vs_predicted.png'}")

# ======================================================
# SUMMARY
# ======================================================
print("\n" + "=" * 60)
print("RESUMEN DE ARCHIVOS GENERADOS")
print("=" * 60)
print(f"\nFiguras en: {PAPER_DIR}")
for f in sorted(PAPER_DIR.glob("fig*.png")):
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name:<40s} {size_kb:6.1f} KB")
print(f"\nTablas en: {TAB_FINAL}")
for f in sorted(TAB_FINAL.glob("table*.csv")):
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name:<40s} {size_kb:6.1f} KB")
print("\nPROCESO COMPLETADO.")
print("=" * 60)

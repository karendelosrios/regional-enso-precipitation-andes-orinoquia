import geopandas as gpd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW, FIGURES_DIR

SHP_DIR = DATA_RAW / "shapefiles"
SHP_PATH = SHP_DIR / "departamento.shp"
OUTPUT_DIR = DATA_RAW / "regions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEPARTAMENTOS_ANDES = [5, 15, 17, 19, 25, 41, 52, 54, 63, 66, 68, 73, 76]
DEPARTAMENTOS_ORINOQUIA = [50, 81, 85, 99]

COLOMBIA_REGIONS = {
    "Andes": DEPARTAMENTOS_ANDES,
    "Orinoquia": DEPARTAMENTOS_ORINOQUIA,
}

print("Cargando shapefile de departamentos...")
gdf = gpd.read_file(SHP_PATH, encoding="latin1")
gdf = gdf.set_crs("EPSG:4326")

print(f"Departamentos cargados: {len(gdf)}")
print(f"CRS: {gdf.crs}")

region_dfs = []
for region_name, codigos in COLOMBIA_REGIONS.items():
    mask = gdf["COD_DANE"].isin(codigos)
    deptos = gdf[mask].copy()
    print(f"\n{region_name}: {len(deptos)} departamentos")
    for _, row in deptos.iterrows():
        print(f"  - {row['NOM_DPTO']} (COD_DANE: {row['COD_DANE']})")

    region_geom = deptos.dissolve().iloc[0].geometry
    region_gdf = gpd.GeoDataFrame(
        {"region": [region_name], "geometry": [region_geom]}, crs="EPSG:4326"
    )
    region_dfs.append(region_gdf)

    out_path = OUTPUT_DIR / f"region_{region_name.lower()}.geojson"
    region_gdf.to_file(out_path, driver="GeoJSON")
    print(f"  Guardado: {out_path}")

regions_all = gpd.pd.concat(region_dfs, ignore_index=True)
regions_all.to_file(OUTPUT_DIR / "regions_andes_orinoquia.geojson", driver="GeoJSON")

print("\nFigura de validacion...")
fig, ax = plt.subplots(1, 1, figsize=(10, 12))

gdf.boundary.plot(ax=ax, linewidth=0.5, color="gray", alpha=0.5)

colors = {"Andes": "#2E86AB", "Orinoquia": "#A23B72"}
for _, row in regions_all.iterrows():
    region = row["region"]
    gpd.GeoSeries(row["geometry"]).plot(
        ax=ax, color=colors[region], alpha=0.6, label=region
    )

handles = [
    plt.Rectangle((0, 0), 1, 1, color=colors[r], alpha=0.6, label=r)
    for r in regions_all["region"]
]
ax.set_title("Regiones de estudio: Andes y Orinoquia colombiana")
ax.legend(handles=handles)
fig_path = FIGURES_DIR / "regions_andes_orinoquia.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"Figura guardada: {fig_path}")

regions_proj = regions_all.to_crs("EPSG:3116")
print("\nResumen:")
for _, row in regions_proj.iterrows():
    area_km2 = row["geometry"].area / 1e6
    print(f"  {row['region']}: {area_km2:,.0f} km2")

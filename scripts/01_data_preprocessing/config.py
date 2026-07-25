from pathlib import Path

# =============================================
# Directorio base: se deriva automáticamente
# config.py está en scripts/ → raíz es parent
# =============================================

BASE_DIR = Path(__file__).resolve().parent.parent

# =============================================
# Datos
# =============================================

DATA_DIR = BASE_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_INTERIM = DATA_DIR / "interim"

CHIRPS_DIR = DATA_RAW / "chirps"
ERA5_DIR = DATA_RAW / "era5"
DEM_DIR = DATA_RAW / "dem"
ONI_DIR = DATA_RAW / "oni"
REGIONS_DIR = DATA_RAW / "regions"
SHAPEFILES_DIR = DATA_RAW / "shapefiles"
IDEAM_DIR = DATA_RAW / "ideam"

# =============================================
# Outputs
# =============================================

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# =============================================
# Scripts
# =============================================

SCRIPTS_DIR = BASE_DIR / "scripts"

# =============================================
# Crear carpetas si no existen
# =============================================

for d in [DATA_PROCESSED, DATA_INTERIM, FIGURES_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)
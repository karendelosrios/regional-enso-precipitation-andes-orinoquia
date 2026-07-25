"""Prepare a clean, auditable Article 1 reanalysis run.

This script does not recalculate climate products. It creates a dated output
tree and records the raw inputs, environment, and analysis decisions that define
one clean Article 1 reanalysis.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from article_pipeline_config import ARTICLE_PIPELINES, steps_for
from config import BASE_DIR, DATA_RAW, OUTPUTS_DIR


ARTICLE_KEY = "article_1_hydroclimate"
RUN_ID = datetime.now().strftime("reanalysis_article1_%Y%m%d")
RUN_DIR = OUTPUTS_DIR / RUN_ID
MANIFEST_DIR = RUN_DIR / "manifest"

RAW_PATTERNS = [
    DATA_RAW / "chirps",
    DATA_RAW / "era5",
    DATA_RAW / "IDEAM",
    DATA_RAW / "ideam",
    DATA_RAW / "ideam_stations",
    DATA_RAW / "indices",
    DATA_RAW / "oni",
    DATA_RAW / "regions",
    DATA_RAW / "shapefiles",
]

HASH_SIZE_LIMIT_MB = 100


def sha256_file(path: Path) -> str | None:
    if path.stat().st_size > HASH_SIZE_LIMIT_MB * 1024 * 1024:
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def package_versions() -> dict[str, str]:
    packages = [
        "numpy",
        "pandas",
        "xarray",
        "geopandas",
        "rasterio",
        "rioxarray",
        "scipy",
        "sklearn",
        "statsmodels",
        "shap",
        "xgboost",
        "pygam",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            module = __import__(pkg)
            versions[pkg] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[pkg] = "not installed"
    return versions


def inventory_inputs() -> pd.DataFrame:
    records = []
    seen: set[Path] = set()
    for root in RAW_PATTERNS:
        if not root.exists():
            records.append(
                {
                    "path": str(root.relative_to(BASE_DIR)),
                    "exists": False,
                    "size_bytes": None,
                    "modified_time": None,
                    "sha256": None,
                    "hash_note": "missing",
                }
            )
            continue
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files:
            if path in seen:
                continue
            seen.add(path)
            size = path.stat().st_size
            digest = sha256_file(path)
            records.append(
                {
                    "path": str(path.relative_to(BASE_DIR)).replace("\\", "/"),
                    "exists": True,
                    "size_bytes": size,
                    "modified_time": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                    "sha256": digest,
                    "hash_note": "sha256" if digest else f"skipped_over_{HASH_SIZE_LIMIT_MB}MB",
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    for subdir in [
        MANIFEST_DIR,
        RUN_DIR / "data_processed",
        RUN_DIR / "figures_main",
        RUN_DIR / "figures_supplement",
        RUN_DIR / "tables_main",
        RUN_DIR / "tables_supplement",
        RUN_DIR / "logs",
        RUN_DIR / "submission_kit",
    ]:
        subdir.mkdir(parents=True, exist_ok=True)

    inventory = inventory_inputs()
    inventory_path = MANIFEST_DIR / "input_file_inventory.csv"
    inventory.to_csv(inventory_path, index=False)

    config = ARTICLE_PIPELINES[ARTICLE_KEY]
    manifest = {
        "run_id": RUN_ID,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(BASE_DIR),
        "article_key": ARTICLE_KEY,
        "article_title": config["title"],
        "article_question": config["question"],
        "pipeline_steps_main": steps_for(ARTICLE_KEY, include_supplement=False),
        "pipeline_steps_with_supplement": steps_for(ARTICLE_KEY, include_supplement=True),
        "git_commit": git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "hash_size_limit_mb": HASH_SIZE_LIMIT_MB,
        "language_rules": {
            "chirps_ideam": "Use comparison/evaluation unless independence is documented.",
            "interpretability": "Use predictive contribution, not causal effect.",
            "forecasting": "Do not frame Article 1 as an operational forecast.",
        },
    }
    (MANIFEST_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    versions = package_versions()
    with (MANIFEST_DIR / "software_versions.txt").open("w", encoding="utf-8") as f:
        f.write(f"Python: {sys.version}\n")
        f.write(f"Platform: {platform.platform()}\n\n")
        for name, version in versions.items():
            f.write(f"{name}: {version}\n")

    print("=" * 72)
    print("ARTICLE 1 REANALYSIS MANIFEST PREPARED")
    print("=" * 72)
    print(f"Run directory: {RUN_DIR}")
    print(f"Manifest: {MANIFEST_DIR / 'run_manifest.json'}")
    print(f"Input inventory: {inventory_path}")
    print(f"Raw files inventoried: {int(inventory['exists'].sum())}")


if __name__ == "__main__":
    main()

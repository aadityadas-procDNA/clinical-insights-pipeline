"""Where data lives.

Default: <repo>/data. On Colab or Kaggle the repo may sit somewhere read-only
or temporary, so CLINICAL_INSIGHTS_DATA can point elsewhere (e.g. a mounted
Drive folder) without touching code.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/clinical_insights/paths.py -> repo
DATA_DIR = Path(os.environ.get("CLINICAL_INSIGHTS_DATA", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST = REPO_ROOT / "data" / "manifest.json"  # committed, so always in the repo

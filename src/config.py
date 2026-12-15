"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SISFALL_DIR = DATA_DIR / "sisfall"
FITBIT_DIR = DATA_DIR / "fitbit"
CACHE_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# SisFall is recorded at 200 Hz; downsampled to 50 Hz to keep training fast.
SISFALL_FS = 200
FS = 50
WINDOW_S = 3.0
STEP_S = 1.0

RANDOM_STATE = 42

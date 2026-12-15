"""Load the SisFall dataset.

SisFall layout: one folder per subject (SA01..SA23 = young adults,
SE01..SE15 = older adults). Each trial file is named
<activity>_<subject>_R<trial>.txt, e.g. F05_SA12_R03.txt.
Activities starting with D are daily activities, F are falls.

Each line has 9 comma-separated raw values ending with ';':
  ADXL345 accelerometer x,y,z | ITG3200 gyroscope x,y,z | MMA8451Q accelerometer x,y,z
Only the first 6 columns are used here.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FS, SISFALL_FS

# Conversion from raw counts to physical units (SisFall readme):
# ADXL345: range +-16 g, 13-bit resolution. ITG3200: range +-2000 deg/s, 16-bit.
ADXL_SCALE = (2 * 16) / (2 ** 13)
GYRO_SCALE = (2 * 2000) / (2 ** 16)

FILE_RE = re.compile(r"^([DF])(\d{2})_(S[AE]\d{2})_R(\d{2})\.txt$", re.IGNORECASE)


def list_trials(root):
    """Return a table of every trial file found under root."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"SisFall folder not found: {root}. Download SisFall and unzip it there."
        )
    rows = []
    for path in sorted(root.rglob("*.txt")):
        m = FILE_RE.match(path.name)
        if not m:
            continue  # skips readme and other non-trial files
        kind, num, subject, trial = m.groups()
        subject = subject.upper()
        rows.append(
            {
                "path": str(path),
                "activity": f"{kind.upper()}{num}",
                "is_fall": kind.upper() == "F",
                "subject": subject,
                "age_group": "older" if subject.startswith("SE") else "young",
                "trial": int(trial),
            }
        )
    if not rows:
        raise FileNotFoundError(f"No SisFall trial files (e.g. D01_SA01_R01.txt) found in {root}")
    df = pd.DataFrame(rows)
    # Some uploads contain the dataset twice (e.g. a nested copy); keep one copy of each trial.
    df["name"] = df["path"].map(lambda x: Path(x).name.upper())
    before = len(df)
    df = df.drop_duplicates(subset="name").drop(columns="name").reset_index(drop=True)
    if len(df) < before:
        print(f"Removed {before - len(df)} duplicate trial files")
    return df


def _parse_slow(path):
    """Line-by-line fallback parser for files the fast reader cannot handle."""
    rows = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip().rstrip(";").strip()
            if not line:
                continue
            parts = [p.strip().rstrip(";") for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                rows.append([float(p) for p in parts[:6]])
            except ValueError:
                continue
    return np.asarray(rows, dtype=float)


def read_trial(path):
    """Read one trial. Returns array (n, 6): accel x,y,z in g, gyro x,y,z in deg/s, at 200 Hz."""
    try:
        df = pd.read_csv(path, header=None, usecols=range(6), skipinitialspace=True)
        arr = df.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
    except Exception:
        arr = _parse_slow(path)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 6:
        raise ValueError(f"Could not read sensor values from {path}")
    arr = arr[:, :6].copy()
    arr[:, :3] *= ADXL_SCALE
    arr[:, 3:6] *= GYRO_SCALE
    return arr


def downsample(arr, src_fs=SISFALL_FS, dst_fs=FS):
    """Downsample by averaging blocks of samples (200 Hz -> 50 Hz averages blocks of 4)."""
    factor = int(round(src_fs / dst_fs))
    if factor <= 1:
        return arr
    n = (len(arr) // factor) * factor
    if n == 0:
        return arr
    return arr[:n].reshape(-1, factor, arr.shape[1]).mean(axis=1)


def load_trial(path):
    """Read a trial and return it at the working sample rate (50 Hz)."""
    return downsample(read_trial(path))

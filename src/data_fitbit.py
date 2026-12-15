"""Load hourly step counts from the Fitbit Fitness Tracker Data (Kaggle).

The dataset contains hourlySteps_merged.csv with columns Id, ActivityHour, StepTotal.
Some versions have two folders (Mar-Apr and Apr-May 2016); every copy of the file
found under the folder is loaded and duplicates are removed.
"""
from pathlib import Path

import pandas as pd


def _parse_times(series):
    try:
        return pd.to_datetime(series, format="%m/%d/%Y %I:%M:%S %p")
    except (ValueError, TypeError):
        return pd.to_datetime(series, errors="coerce")


def load_hourly_steps(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Fitbit folder not found: {root}. Download the Kaggle dataset and unzip it there."
        )
    files = [p for p in root.rglob("*.csv") if p.name.lower() == "hourlysteps_merged.csv"]
    if not files:
        raise FileNotFoundError(f"No hourlySteps_merged.csv found under {root}")
    parts = []
    for f in files:
        df = pd.read_csv(f)
        cols = {c.lower(): c for c in df.columns}
        missing = {"id", "activityhour", "steptotal"} - set(cols)
        if missing:
            raise ValueError(f"{f} is missing columns: {missing}")
        parts.append(pd.DataFrame({
            "user_id": df[cols["id"]].astype(str),
            "time": _parse_times(df[cols["activityhour"]]),
            "steps": pd.to_numeric(df[cols["steptotal"]], errors="coerce"),
        }))
    out = pd.concat(parts, ignore_index=True).dropna(subset=["time", "steps"])
    out = out.drop_duplicates(subset=["user_id", "time"]).sort_values(["user_id", "time"])
    return out.reset_index(drop=True)


def daily_matrix(df, user_id):
    """One row per day, 24 columns (hours 0-23) of step counts. Missing hours are NaN."""
    d = df[df["user_id"] == str(user_id)].copy()
    d["date"] = d["time"].dt.normalize()
    d["hour"] = d["time"].dt.hour
    mat = d.pivot_table(index="date", columns="hour", values="steps", aggfunc="sum")
    return mat.reindex(columns=range(24)).astype(float)


def valid_day_mask(mat, min_steps=500):
    """Days with all 24 hours recorded and enough steps that the tracker was clearly worn."""
    full = mat.notna().all(axis=1)
    enough = mat.fillna(0).sum(axis=1) >= min_steps
    return (full & enough).to_numpy()


def users(df):
    return sorted(df["user_id"].unique())


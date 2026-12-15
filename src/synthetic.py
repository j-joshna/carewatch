"""Generate small fake datasets in the same file formats as SisFall and Fitbit.

These exist only to test that the code runs end to end without downloading anything.
Results computed on them mean nothing and must not be reported.
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .data_sisfall import ADXL_SCALE, GYRO_SCALE

MMA_SCALE = (2 * 8) / (2 ** 14)
FS_RAW = 200


def _adl_signal(rng, seconds, vigor):
    t = np.arange(int(seconds * FS_RAW)) / FS_RAW
    acc = np.zeros((len(t), 3))
    acc[:, 1] = -1.0 + vigor * 0.3 * np.sin(2 * np.pi * 1.8 * t)
    acc[:, 0] = vigor * 0.15 * np.sin(2 * np.pi * 0.9 * t)
    acc += rng.normal(0, 0.03, acc.shape)
    if rng.random() < 0.5:  # e.g. sitting down quickly: a moderate bump
        i = int(rng.integers(FS_RAW, len(t) - FS_RAW))
        acc[i:i + 20, 1] -= rng.uniform(0.5, 1.0)
    gyr = rng.normal(0, 8, acc.shape) + vigor * 30 * np.sin(2 * np.pi * 1.8 * t)[:, None]
    return acc, gyr


def _fall_signal(rng, seconds=15):
    acc, gyr = _adl_signal(rng, seconds, vigor=0.6)
    start = int(rng.uniform(4, 7) * FS_RAW)
    ff = int(0.3 * FS_RAW)
    acc[start:start + ff] = rng.normal(0, 0.1, (ff, 3)) + [0, -0.25, 0]
    imp = start + ff
    peak = rng.uniform(3.0, 6.0)
    acc[imp:imp + 25] = [0.5 * peak, -peak, 0.3 * peak]
    gyr[start:imp + 40] += rng.normal(0, 150, (imp + 40 - start, 3))
    lie = imp + 25
    acc[lie:] = [0.05, 0.0, -1.0] + rng.normal(0, 0.02, (len(acc) - lie, 3))
    gyr[lie:] = rng.normal(0, 2, (len(gyr) - lie, 3))
    return acc, gyr


def _write_trial(path, acc, gyr):
    a = np.round(acc / ADXL_SCALE).astype(int)
    g = np.round(gyr / GYRO_SCALE).astype(int)
    m = np.round(acc / MMA_SCALE).astype(int)
    with open(path, "w") as f:
        for r in np.hstack([a, g, m]):
            f.write(" " + ",".join(f"{v:4d}" for v in r) + ";\n")


def make_sisfall_like(out_dir, seed=0):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.rglob("*.txt")):
        return out_dir
    rng = np.random.default_rng(seed)
    subjects = [f"SA{i:02d}" for i in range(1, 7)] + [f"SE{i:02d}" for i in range(1, 4)]
    for s in subjects:
        d = out_dir / s
        d.mkdir(parents=True, exist_ok=True)
        for act in range(1, 5):
            for r in range(1, 3):
                acc, gyr = _adl_signal(rng, rng.uniform(12, 25), vigor=rng.uniform(0.3, 1.2))
                _write_trial(d / f"D{act:02d}_{s}_R{r:02d}.txt", acc, gyr)
        if s.startswith("SA") or s == "SE01":
            for act in range(1, 4):
                for r in range(1, 3):
                    acc, gyr = _fall_signal(rng)
                    _write_trial(d / f"F{act:02d}_{s}_R{r:02d}.txt", acc, gyr)
    (out_dir / "Readme.txt").write_text("synthetic SisFall-format data for tests\n")
    return out_dir


def make_fitbit_like(out_dir, n_users=6, n_days=45, seed=0):
    out_dir = Path(out_dir)
    path = out_dir / "hourlySteps_merged.csv"
    if path.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = datetime(2016, 3, 12)
    lines = ["Id,ActivityHour,StepTotal"]
    for u in range(n_users):
        uid = 1503960366 + u * 1111111
        daily = rng.uniform(3000, 12000)
        wake = int(rng.integers(6, 9))
        profile = np.zeros(24)
        profile[wake:22] = 1.0
        profile[12:14] *= 1.6
        profile[17:19] *= 1.4
        profile /= profile.sum()
        for day in range(n_days):
            date = start + timedelta(days=day)
            nonwear = rng.random() < 0.05
            missing = rng.random() < 0.03
            scale = daily * rng.uniform(0.7, 1.3)
            for h in range(24):
                if missing and h >= 18:
                    continue
                steps = 0 if nonwear else int(rng.poisson(max(scale * profile[h], 0.1)))
                t = date + timedelta(hours=h)
                hr12 = t.hour % 12 or 12
                ampm = "AM" if t.hour < 12 else "PM"
                lines.append(f"{uid},{t.month}/{t.day}/{t.year} {hr12}:00:00 {ampm},{steps}")
    path.write_text("\n".join(lines) + "\n")
    return out_dir

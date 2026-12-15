"""Sliding windows and per-window features for fall detection."""
import numpy as np

from .config import FS, STEP_S, WINDOW_S

FEATURE_NAMES = [
    "acc_max",          # peak acceleration magnitude (impact)
    "acc_min",          # lowest magnitude (free fall before impact)
    "acc_mean",
    "acc_std",
    "acc_range",
    "acc_p95",
    "jerk_max",         # fastest change in acceleration
    "gyro_max",         # fastest rotation
    "gyro_mean",
    "tilt_change_deg",  # body orientation change, start vs end of window
    "post_peak_std",    # how still the person is after the impact
    "second_half_std",
]


def magnitude(xyz):
    return np.sqrt((xyz ** 2).sum(axis=1))


def window_features(win, fs=FS):
    """Compute the features above for one window of shape (n, 6)."""
    acc, gyr = win[:, :3], win[:, 3:6]
    smv = magnitude(acc)
    gmag = magnitude(gyr)
    n = len(smv)

    jerk = np.abs(np.diff(smv)) * fs if n > 1 else np.zeros(1)

    edge = max(1, int(0.5 * fs))
    g_start = acc[:edge].mean(axis=0)
    g_end = acc[-edge:].mean(axis=0)
    denom = np.linalg.norm(g_start) * np.linalg.norm(g_end)
    cos = float(np.dot(g_start, g_end) / denom) if denom > 1e-9 else 1.0
    tilt = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    peak = int(np.argmax(smv))
    after = smv[peak:]
    post_std = float(after.std()) if len(after) > 1 else 0.0

    feats = [
        smv.max(),
        smv.min(),
        smv.mean(),
        smv.std(),
        smv.max() - smv.min(),
        np.percentile(smv, 95),
        jerk.max(),
        gmag.max(),
        gmag.mean(),
        tilt,
        post_std,
        smv[n // 2:].std(),
    ]
    return np.asarray(feats, dtype=float)


def window_starts(n_samples, fs=FS, window_s=WINDOW_S, step_s=STEP_S):
    win = int(window_s * fs)
    step = max(1, int(step_s * fs))
    if n_samples <= win:
        return [0]
    return list(range(0, n_samples - win + 1, step))


def _get_window(sig, start, win):
    w = sig[start:start + win]
    if len(w) < win:  # pad short recordings with the last sample
        pad = np.repeat(w[-1:], win - len(w), axis=0)
        w = np.vstack([w, pad])
    return w


def trial_windows(sig, is_fall, fs=FS, window_s=WINDOW_S, step_s=STEP_S):
    """Cut one trial into labelled windows.

    Daily-activity trials: every window is labelled 0.
    Fall trials: only windows that contain the impact (peak acceleration) are kept
    and labelled 1. The walking before and lying after a fall are left out of training
    because they are not falls on their own.

    Returns (features (k, F), labels (k,), start_indices (k,)).
    """
    win = int(window_s * fs)
    smv = magnitude(sig[:, :3])
    peak = int(np.argmax(smv))
    X, y, starts = [], [], []
    for s in window_starts(len(sig), fs, window_s, step_s):
        if is_fall and not (s <= peak < s + win):
            continue
        X.append(window_features(_get_window(sig, s, win), fs))
        y.append(1 if is_fall else 0)
        starts.append(s)
    if not X:  # fall peak not covered (only possible for very short trials)
        s = max(0, min(peak - win // 2, len(sig) - win))
        X.append(window_features(_get_window(sig, s, win), fs))
        y.append(1 if is_fall else 0)
        starts.append(s)
    return np.vstack(X), np.asarray(y), np.asarray(starts)


def stream_features(sig, fs=FS, window_s=WINDOW_S, step_s=STEP_S):
    """Features for every sliding window of a signal (used at prediction time)."""
    win = int(window_s * fs)
    starts = window_starts(len(sig), fs, window_s, step_s)
    X = np.vstack([window_features(_get_window(sig, s, win), fs) for s in starts])
    return X, np.asarray(starts)

"""Personal activity baseline: is today unusual *for this person*?

For each hour of the day, today's cumulative step count is compared with the same
person's cumulative steps at that hour over their recent valid days, using a
robust z-score (median and median absolute deviation). A second rule catches a run
of hours with zero steps at times when the person is normally active.

Usage:
    python -m src.baseline               # evaluate on Fitbit data in data/fitbit/
    python -m src.baseline --synthetic   # quick run on generated test data
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data_fitbit import daily_matrix, load_hourly_steps, users, valid_day_mask

LEVELS = ["ok", "checkin", "caregiver"]


@dataclass
class BaselineConfig:
    min_history_days: int = 7      # valid past days needed before scoring
    max_history_days: int = 14     # most recent valid days used
    min_valid_day_steps: int = 500
    day_start_hour: int = 9        # no alerts before this hour (sleep / slow mornings)
    day_end_hour: int = 21         # no alerts after this hour
    z_checkin: float = -2.5
    z_caregiver: float = -3.5
    active_hour_steps: float = 100.0  # an hour counts as "normally active" above this median
    inactive_hours_checkin: int = 2
    inactive_hours_caregiver: int = 3


def robust_z(today_cum, hist_cum):
    """Robust z-score of today's cumulative steps against past days, per hour."""
    med = np.median(hist_cum, axis=0)
    mad = np.median(np.abs(hist_cum - med), axis=0)
    # Floor on the spread so near-identical history does not make tiny changes look extreme.
    scale = 1.4826 * mad + np.maximum(50.0, 0.1 * med)
    return (today_cum - med) / scale


def assess(history, today, hour, cfg=BaselineConfig()):
    """Assess the day using hours 0..hour-1 (completed hours only).

    history: array (days, 24) of past valid days. today: array (24,).
    Returns dict with level ('ok' / 'checkin' / 'caregiver'), z, inactive_hours, reason.
    """
    history = np.asarray(history, dtype=float)
    today = np.nan_to_num(np.asarray(today, dtype=float))
    result = {"hour": hour, "level": "ok", "z": float("nan"), "inactive_hours": 0, "reason": ""}
    if hour < cfg.day_start_hour or hour > cfg.day_end_hour or len(history) == 0:
        return result
    last = hour - 1  # last completed hour
    z = robust_z(np.cumsum(today)[last], np.cumsum(history, axis=1)[:, last])
    result["z"] = float(z)

    # Zero-step hours in a row, ending at the last completed hour, during normally active hours.
    usual = np.median(history, axis=0)
    run = 0
    for h in range(last, -1, -1):
        if today[h] > 0:
            break
        if usual[h] >= cfg.active_hour_steps:
            run += 1
    result["inactive_hours"] = run

    if z <= cfg.z_caregiver or run >= cfg.inactive_hours_caregiver:
        result["level"] = "caregiver"
    elif z <= cfg.z_checkin or run >= cfg.inactive_hours_checkin:
        result["level"] = "checkin"
    if result["level"] != "ok":
        result["reason"] = (f"activity far below usual (z={z:.1f})" if run < cfg.inactive_hours_checkin
                            else f"no steps for {run} h when usually active")
    return result


def first_alert_hour(history, today, cfg, start_hour=None):
    """First hour at which assess() raises at least a check-in, or None."""
    start = cfg.day_start_hour if start_hour is None else max(start_hour, cfg.day_start_hour)
    for h in range(start, cfg.day_end_hour + 1):
        if assess(history, today, h, cfg)["level"] != "ok":
            return h
    return None


def evaluate(df, cfg=BaselineConfig(), seed=config.RANDOM_STATE, results_dir=None):
    """Compare a personal baseline with a population baseline.

    Normal days: any alert is a false alert.
    Injected anomaly days: a copy of a real day with zero steps from a random onset hour
    (10:00-15:00) onward; the alert should come soon after the onset.
    """
    rng = np.random.default_rng(seed)
    mats = {u: daily_matrix(df, u) for u in users(df)}
    valid = {u: mats[u].to_numpy()[valid_day_mask(mats[u], cfg.min_valid_day_steps)] for u in mats}
    rows = []
    for u, days in valid.items():
        if len(days) <= cfg.min_history_days:
            continue
        others = np.vstack([d for v, d in valid.items() if v != u and len(d)] or [np.empty((0, 24))])
        for i in range(cfg.min_history_days, len(days)):
            personal = days[max(0, i - cfg.max_history_days):i]
            if len(others) == 0:
                continue
            population = others[rng.choice(len(others), size=min(len(others), 200), replace=False)]
            today = days[i]
            onset = int(rng.integers(10, 16))
            anomaly = today.copy()
            anomaly[onset:] = 0
            for name, hist in (("personal", personal), ("population", population)):
                fa = first_alert_hour(hist, today, cfg)
                det = first_alert_hour(hist, anomaly, cfg, start_hour=onset + 1)
                early = first_alert_hour(hist, anomaly, cfg)
                rows.append({
                    "user_id": u, "day_index": i, "baseline": name, "onset_hour": onset,
                    "false_alert": fa is not None,
                    "anomaly_detected": det is not None,
                    "delay_hours": (det - onset) if det is not None else np.nan,
                    "alert_before_onset": early is not None and early <= onset,
                })
    res = pd.DataFrame(rows)
    if res.empty:
        raise ValueError("Not enough valid days per user to evaluate (need more than min_history_days).")
    # A day that already alerts without the injected anomaly would count as a "detection"
    # for free, so detection is also reported only on days with no false alert.
    clean = res[~res["false_alert"]]
    summary = res.groupby("baseline").agg(
        days_scored=("false_alert", "size"),
        users=("user_id", "nunique"),
        false_alert_rate_normal_days=("false_alert", "mean"),
        anomaly_detection_rate=("anomaly_detected", "mean"),
        median_delay_hours=("delay_hours", "median"),
    )
    summary["detection_rate_on_quiet_days"] = clean.groupby("baseline")["anomaly_detected"].mean()
    summary["median_delay_on_quiet_days"] = clean.groupby("baseline")["delay_hours"].median()
    summary = summary.reset_index()
    if results_dir is not None:
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(results_dir / "baseline_details.csv", index=False)
        summary.to_csv(results_dir / "baseline_metrics.csv", index=False)
        plot_example(valid, cfg, results_dir / "baseline_example.png")
    return summary, res


def plot_example(valid, cfg, out_path):
    """Plot one user's usual cumulative steps vs a normal day and an inactive day."""
    u = max(valid, key=lambda k: len(valid[k]))
    days = valid[u]
    if len(days) <= cfg.min_history_days:
        return
    hist = days[-cfg.max_history_days - 1:-1]
    today = days[-1]
    anomaly = today.copy()
    anomaly[12:] = 0
    cum = np.cumsum(hist, axis=1)
    hours = np.arange(1, 25)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(hours, np.percentile(cum, 10, axis=0), np.percentile(cum, 90, axis=0),
                    color="#4C72B0", alpha=0.2, label="usual range (10th-90th pct)")
    ax.plot(hours, np.median(cum, axis=0), color="#4C72B0", label="usual (median)")
    ax.plot(hours, np.cumsum(today), color="#55A868", label="normal day")
    ax.plot(hours, np.cumsum(anomaly), color="#C44E52", label="inactive from 12:00")
    alert = first_alert_hour(hist, anomaly, cfg, start_hour=13)
    if alert is not None:
        ax.axvline(alert, color="#C44E52", ls="--", lw=1)
        ax.text(alert + 0.2, ax.get_ylim()[1] * 0.9, f"alert at {alert}:00", color="#C44E52")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Cumulative steps")
    ax.set_title("Personal baseline: one user")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(config.FITBIT_DIR))
    p.add_argument("--synthetic", action="store_true", help="use generated test data instead of Fitbit")
    p.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    args = p.parse_args(argv)
    results_dir = Path(args.results_dir)
    if args.synthetic:
        from .synthetic import make_fitbit_like

        data_dir = make_fitbit_like(config.SYNTHETIC_DIR / "fitbit")
        results_dir = results_dir / "synthetic"
        print("NOTE: synthetic data - these numbers only check the code runs, do not report them.")
    else:
        data_dir = Path(args.data_dir)
    df = load_hourly_steps(data_dir)
    print(f"Loaded {len(df)} hourly rows for {df['user_id'].nunique()} users")
    summary, _ = evaluate(df, results_dir=results_dir)
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\nSaved results to {results_dir}")
    return summary


if __name__ == "__main__":
    main()

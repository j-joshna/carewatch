"""Replay one day through the full pipeline: baseline -> fall model -> alert engine.

Example:
    python -m src.simulate --fall-at 15:20 --inactive-from 13
    python -m src.simulate --fall-at 15:20 --responds        # person presses "I'm okay"
    python -m src.simulate --synthetic --fall-at 15:20       # no downloads needed

The day's step counts come from one Fitbit user. The fall signal is a real SisFall
fall recording inserted at the chosen time and passed through the trained model.
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .alerts import LEVEL_ORDER, AlertEngine, ConsoleNotifier, TelegramNotifier
from .baseline import BaselineConfig, assess
from .data_fitbit import daily_matrix, load_hourly_steps, users, valid_day_mask
from .data_sisfall import list_trials, load_trial
from .features import stream_features


def pick_day(df, cfg, user=None, day_index=None):
    """Choose a user and a valid day that has enough valid history before it."""
    candidates = [str(user)] if user else users(df)
    for u in candidates:
        mat = daily_matrix(df, u)
        mask = valid_day_mask(mat, cfg.min_valid_day_steps)
        days = mat.to_numpy()[mask]
        dates = mat.index[mask]
        if len(days) <= cfg.min_history_days:
            continue
        i = len(days) - 1 if day_index is None else int(day_index)
        if not cfg.min_history_days <= i < len(days):
            raise ValueError(f"day-index must be between {cfg.min_history_days} and {len(days) - 1}")
        hist = days[max(0, i - cfg.max_history_days):i]
        return u, dates[i], hist, days[i].copy()
    raise ValueError("No user has enough valid days. Try another --user or check the data.")


def detect_fall(model_bundle, signal):
    """Run the fall model over a signal; return the highest fall probability."""
    X, _ = stream_features(signal, model_bundle["fs"], model_bundle["window_s"], model_bundle["step_s"])
    prob = model_bundle["model"].predict_proba(X)[:, 1]
    return float(prob.max())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--sisfall-dir", default=str(config.SISFALL_DIR))
    p.add_argument("--fitbit-dir", default=str(config.FITBIT_DIR))
    p.add_argument("--models-dir", default=str(config.MODELS_DIR))
    p.add_argument("--user", default=None, help="Fitbit user Id (default: first user with enough data)")
    p.add_argument("--day-index", type=int, default=None, help="which valid day to replay")
    p.add_argument("--fall-at", default=None, help="time of a fall, e.g. 15:20")
    p.add_argument("--inactive-from", type=int, default=None, help="hour from which the person stops moving")
    p.add_argument("--responds", action="store_true", help="person presses 'I'm okay' after 30 s")
    p.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    args = p.parse_args(argv)

    cfg = BaselineConfig()
    results_dir = Path(args.results_dir)
    if args.synthetic:
        from .synthetic import make_fitbit_like, make_sisfall_like

        fitbit_dir = make_fitbit_like(config.SYNTHETIC_DIR / "fitbit")
        sisfall_dir = make_sisfall_like(config.SYNTHETIC_DIR / "sisfall")
        model_path = Path(args.models_dir) / "fall_model_synthetic.joblib"
        results_dir = results_dir / "synthetic"
    else:
        fitbit_dir, sisfall_dir = Path(args.fitbit_dir), Path(args.sisfall_dir)
        model_path = Path(args.models_dir) / "fall_model.joblib"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_hourly_steps(fitbit_dir)
    user, date, history, today = pick_day(df, cfg, args.user, args.day_index)
    if args.inactive_from is not None:
        today[args.inactive_from:] = 0
    date = pd.Timestamp(date).to_pydatetime()
    print(f"Replaying user {user}, {date:%Y-%m-%d} ({len(history)} days of history)\n")

    fall_time, fall_prob, threshold = None, None, None
    if args.fall_at:
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Train it first: python -m src.train_fall"
                + (" --synthetic" if args.synthetic else ""))
        bundle = joblib.load(model_path)
        threshold = bundle["threshold"]
        trials = list_trials(sisfall_dir)
        fall_trial = trials[trials["is_fall"]].iloc[0]
        fall_prob = detect_fall(bundle, load_trial(fall_trial["path"]))
        hh, mm = (int(x) for x in args.fall_at.split(":"))
        fall_time = date.replace(hour=hh, minute=mm)
        print(f"Fall signal: {Path(fall_trial['path']).name}, model probability {fall_prob:.2f}\n")

    notifiers = [ConsoleNotifier()]
    tg = TelegramNotifier()
    if tg.enabled:
        notifiers.append(tg)
    engine = AlertEngine(notifiers)

    t = date.replace(hour=6)
    end = date.replace(hour=23, minute=59)
    hourly = []
    while t <= end:
        if t.minute == 0 and t.second == 0:
            a = assess(history, today, t.hour, cfg)
            hourly.append(a)
            engine.on_activity(t, a)
        if fall_time is not None and t == fall_time and fall_prob >= threshold:
            engine.on_fall(t, fall_prob)
        if args.responds and engine.pending_fall is not None and t - engine.pending_fall >= timedelta(seconds=30):
            engine.user_ok(t)
        engine.tick(t)
        t += timedelta(seconds=30)

    log = pd.DataFrame([a.as_dict() for a in engine.log])
    log.to_csv(results_dir / "alert_timeline.csv", index=False)
    plot_timeline(history, today, engine.log, date, results_dir / "alert_timeline.png")
    print(f"\nSaved {results_dir / 'alert_timeline.csv'} and alert_timeline.png")
    return engine.log


def plot_timeline(history, today, alerts, date, out_path):
    hours = np.arange(24)
    usual = np.median(history, axis=0)
    colors = {"info": "#8C8C8C", "checkin": "#DD8452", "caregiver": "#C44E52", "urgent": "#8B0000"}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(hours, today, width=0.9, align="edge", color="#4C72B0", alpha=0.7, label="steps today")
    ax.plot(hours + 0.5, usual, color="black", lw=1.5, label="usual (median of past days)")
    top = max(float(np.nanmax(usual)), float(np.nanmax(today)), 1.0)
    for a in alerts:
        x = a.time.hour + a.time.minute / 60
        ax.axvline(x, color=colors[a.level], ls="--", lw=1)
        ax.text(x + 0.1, top * (0.95 - 0.1 * LEVEL_ORDER[a.level]), a.level, color=colors[a.level], fontsize=8)
    ax.set_xlim(0, 24)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Steps per hour")
    ax.set_title(f"Alert timeline, {date:%Y-%m-%d}")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

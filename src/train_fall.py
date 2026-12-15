"""Train and evaluate the fall detector on SisFall.

Evaluation is subject-wise: in every fold, the people in the test set never appear
in the training set. A simple acceleration-threshold detector is evaluated the same
way as a baseline to compare against.

Usage:
    python -m src.train_fall                    # real SisFall data in data/sisfall/
    python -m src.train_fall --synthetic        # quick run on generated test data
"""
import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from . import config
from .data_sisfall import list_trials, load_trial
from .features import FEATURE_NAMES, trial_windows

ACC_MAX = FEATURE_NAMES.index("acc_max")


def build_dataset(data_dir, cache_path=None):
    """Extract labelled windows from every trial. Cached so this only runs once."""
    trials = list_trials(data_dir)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if int(cached["n_trials"]) == len(trials):
            print(f"Loaded cached windows from {cache_path}")
            return trials, cached["X"], cached["y"], cached["trial_idx"]

    X_parts, y_parts, idx_parts = [], [], []
    skipped = 0
    for i, row in enumerate(trials.itertuples(index=False)):
        try:
            sig = load_trial(row.path)
        except ValueError as err:
            print(f"  skipping: {err}")
            skipped += 1
            continue
        X, y, _ = trial_windows(sig, row.is_fall)
        X_parts.append(X)
        y_parts.append(y)
        idx_parts.append(np.full(len(y), i))
        if (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(trials)} trials")
    if skipped:
        print(f"Skipped {skipped} unreadable files")

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    trial_idx = np.concatenate(idx_parts)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y, trial_idx=trial_idx, n_trials=len(trials))
    return trials, X, y, trial_idx


def best_threshold(acc_max, y):
    """Pick the acceleration threshold (in g) with the best F1 on training data."""
    best_t, best_f1 = 2.0, -1.0
    for t in np.arange(1.2, 6.01, 0.05):
        f1 = f1_score(y, (acc_max >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def count_alarm_events(flags):
    """Count separate alarm events: consecutive flagged windows count as one event."""
    flags = np.asarray(flags, dtype=bool)
    if flags.size == 0:
        return 0
    return int(flags[0]) + int(np.sum(flags[1:] & ~flags[:-1]))


def evaluate(name, pred, y, trial_idx, trials, adl_hours_by_trial):
    """Window-level and trial-level metrics for one detector."""
    out = {
        "detector": name,
        "window_recall": recall_score(y, pred, zero_division=0),
        "window_precision": precision_score(y, pred, zero_division=0),
        "window_f1": f1_score(y, pred, zero_division=0),
    }
    fall_detected, adl_flagged = [], []
    adl_events, adl_hours = 0, 0.0
    adl_events_age = {"young": 0, "older": 0}
    adl_hours_age = {"young": 0.0, "older": 0.0}
    for t in np.unique(trial_idx):
        mask = trial_idx == t
        info = trials.iloc[t]
        if info["is_fall"]:
            fall_detected.append(bool(pred[mask].any()))
        else:
            adl_flagged.append(bool(pred[mask].any()))
            ev = count_alarm_events(pred[mask])
            hrs = adl_hours_by_trial[t]
            adl_events += ev
            adl_hours += hrs
            adl_events_age[info["age_group"]] += ev
            adl_hours_age[info["age_group"]] += hrs
    out["fall_trials_detected"] = float(np.mean(fall_detected)) if fall_detected else float("nan")
    out["adl_trials_with_false_alarm"] = float(np.mean(adl_flagged)) if adl_flagged else float("nan")
    out["false_alarms_per_hour_adl"] = adl_events / adl_hours if adl_hours > 0 else float("nan")
    for g in ("young", "older"):
        h = adl_hours_age[g]
        out[f"false_alarms_per_hour_adl_{g}"] = adl_events_age[g] / h if h > 0 else float("nan")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(config.SISFALL_DIR))
    p.add_argument("--synthetic", action="store_true", help="use generated test data instead of SisFall")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    p.add_argument("--models-dir", default=str(config.MODELS_DIR))
    args = p.parse_args(argv)

    from pathlib import Path

    results_dir, models_dir = Path(args.results_dir), Path(args.models_dir)
    if args.synthetic:
        from .synthetic import make_sisfall_like

        data_dir = config.SYNTHETIC_DIR / "sisfall"
        make_sisfall_like(data_dir)
        results_dir = results_dir / "synthetic"
        cache = None
        print("NOTE: synthetic data - these numbers only check the code runs, do not report them.")
    else:
        data_dir = Path(args.data_dir)
        cache = config.CACHE_DIR / "sisfall_windows.npz"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading trials from {data_dir}")
    trials, X, y, trial_idx = build_dataset(data_dir, cache)
    groups = trials["subject"].to_numpy()[trial_idx]
    n_subjects = len(np.unique(groups))
    print(f"{len(trials)} trials, {n_subjects} subjects, {len(y)} windows ({int(y.sum())} fall windows)")

    # Hours of daily-activity recording per trial, for false alarms per hour.
    win_count = np.bincount(trial_idx, minlength=len(trials))
    adl_hours_by_trial = (win_count * config.STEP_S + (config.WINDOW_S - config.STEP_S)) / 3600.0

    n_folds = max(2, min(args.folds, n_subjects))
    gkf = GroupKFold(n_splits=n_folds)
    rf_pred = np.zeros_like(y)
    rf_prob = np.zeros(len(y), dtype=float)
    thr_pred = np.zeros_like(y)
    thresholds = []
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        assert set(groups[tr]).isdisjoint(groups[te]), "subject leaked between train and test"
        clf = RandomForestClassifier(
            n_estimators=args.n_estimators,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        clf.fit(X[tr], y[tr])
        rf_prob[te] = clf.predict_proba(X[te])[:, 1]
        rf_pred[te] = (rf_prob[te] >= 0.5).astype(int)
        t = best_threshold(X[tr, ACC_MAX], y[tr])
        thresholds.append(t)
        thr_pred[te] = (X[te, ACC_MAX] >= t).astype(int)
        print(f"  fold {fold + 1}/{n_folds}: test subjects {sorted(set(groups[te]))}")

    rows = [
        evaluate("random_forest", rf_pred, y, trial_idx, trials, adl_hours_by_trial),
        evaluate(f"threshold_{np.mean(thresholds):.2f}g", thr_pred, y, trial_idx, trials, adl_hours_by_trial),
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / "fall_metrics.csv", index=False)
    print("\n" + metrics.round(3).to_string(index=False))

    # Confusion matrix (window level, random forest).
    cm = confusion_matrix(y, rf_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["No fall", "Fall"])
    ax.set_yticks([0, 1], ["No fall", "Fall"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Fall detection (subject-wise CV)")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Final model on all subjects, saved for the simulator.
    final = RandomForestClassifier(
        n_estimators=args.n_estimators,
        class_weight="balanced",
        min_samples_leaf=2,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    final.fit(X, y)
    imp = pd.Series(final.feature_importances_, index=FEATURE_NAMES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Feature importance (random forest)")
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    model_name = "fall_model_synthetic.joblib" if args.synthetic else "fall_model.joblib"
    joblib.dump(
        {"model": final, "features": FEATURE_NAMES, "threshold": 0.5,
         "fs": config.FS, "window_s": config.WINDOW_S, "step_s": config.STEP_S},
        models_dir / model_name,
    )
    with open(results_dir / "fall_metrics.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved metrics and figures to {results_dir}")
    print(f"Saved model to {models_dir / model_name}")
    return metrics


if __name__ == "__main__":
    main()

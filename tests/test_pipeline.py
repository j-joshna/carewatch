"""End-to-end checks on small generated datasets. Run with: python -m pytest -q"""
from datetime import datetime, timedelta

import numpy as np
import pytest

from src import config
from src.alerts import AlertEngine
from src.baseline import BaselineConfig, assess, evaluate
from src.data_fitbit import daily_matrix, load_hourly_steps, valid_day_mask
from src.data_sisfall import list_trials, load_trial, read_trial
from src.features import FEATURE_NAMES, stream_features, trial_windows
from src.synthetic import make_fitbit_like, make_sisfall_like
from src.train_fall import count_alarm_events


@pytest.fixture(scope="session")
def sisfall_dir(tmp_path_factory):
    return make_sisfall_like(tmp_path_factory.mktemp("sisfall"))


@pytest.fixture(scope="session")
def fitbit_dir(tmp_path_factory):
    return make_fitbit_like(tmp_path_factory.mktemp("fitbit"))


def test_list_trials_ignores_readme(sisfall_dir):
    trials = list_trials(sisfall_dir)
    assert len(trials) > 0
    assert trials["path"].str.endswith(".txt").all()
    assert not trials["path"].str.contains("Readme").any()
    assert set(trials["age_group"]) == {"young", "older"}


def test_units_are_physical(sisfall_dir):
    trials = list_trials(sisfall_dir)
    adl = read_trial(trials[~trials["is_fall"]].iloc[0]["path"])
    smv = np.linalg.norm(adl[:, :3], axis=1)
    assert 0.7 < np.median(smv) < 1.3  # standing/walking is close to 1 g


def test_downsampled_to_50hz(sisfall_dir):
    trials = list_trials(sisfall_dir)
    path = trials.iloc[0]["path"]
    assert len(load_trial(path)) == len(read_trial(path)) // 4


def test_fall_windows_contain_impact(sisfall_dir):
    trials = list_trials(sisfall_dir)
    sig = load_trial(trials[trials["is_fall"]].iloc[0]["path"])
    X, y, starts = trial_windows(sig, True)
    assert (y == 1).all() and len(y) >= 1
    assert X.shape[1] == len(FEATURE_NAMES)
    assert np.isfinite(X).all()
    assert X[:, FEATURE_NAMES.index("acc_max")].max() > 2.5


def test_short_signal_is_padded():
    sig = np.tile([0, -1, 0, 0, 0, 0], (20, 1)).astype(float)
    X, starts = stream_features(sig)
    assert X.shape == (1, len(FEATURE_NAMES)) and np.isfinite(X).all()


def test_count_alarm_events():
    assert count_alarm_events([0, 1, 1, 0, 1, 0, 0, 1, 1, 1]) == 3
    assert count_alarm_events([]) == 0


def test_fitbit_parsing(fitbit_dir):
    df = load_hourly_steps(fitbit_dir)
    assert df["time"].notna().all()
    u = df["user_id"].iloc[0]
    mat = daily_matrix(df, u)
    assert list(mat.columns) == list(range(24))
    mask = valid_day_mask(mat)
    assert mask.sum() > 7


def test_assess_flags_inactivity_not_normal_day():
    rng = np.random.default_rng(1)
    profile = np.r_[np.zeros(7), np.full(15, 400.0), np.zeros(2)]
    history = rng.poisson(profile, size=(14, 24)).astype(float)
    normal = rng.poisson(profile).astype(float)
    cfg = BaselineConfig()
    assert all(assess(history, normal, h, cfg)["level"] == "ok" for h in range(24))
    inactive = normal.copy()
    inactive[11:] = 0
    levels = [assess(history, inactive, h, cfg)["level"] for h in range(12, 16)]
    assert "checkin" in levels or "caregiver" in levels
    assert assess(history, inactive, 15, cfg)["level"] == "caregiver"


def test_no_alerts_outside_waking_hours():
    history = np.full((10, 24), 300.0)
    today = np.zeros(24)
    assert assess(history, today, 3)["level"] == "ok"


def test_baseline_evaluation_runs(fitbit_dir, tmp_path):
    df = load_hourly_steps(fitbit_dir)
    summary, details = evaluate(df, results_dir=tmp_path)
    assert set(summary["baseline"]) == {"personal", "population"}
    assert (tmp_path / "baseline_metrics.csv").exists()
    assert (tmp_path / "baseline_example.png").exists()


def test_fall_without_response_escalates_to_urgent():
    eng = AlertEngine(notifiers=[])
    t0 = datetime(2026, 1, 1, 15, 0)
    eng.on_fall(t0, 0.9)
    eng.tick(t0 + timedelta(seconds=30))
    assert not any(a.level == "urgent" for a in eng.log)
    eng.tick(t0 + timedelta(seconds=60))
    urgent = [a for a in eng.log if a.level == "urgent"]
    assert len(urgent) == 1 and urgent[0].recipients == ["caregiver", "family"]


def test_fall_cancelled_by_person():
    eng = AlertEngine(notifiers=[])
    t0 = datetime(2026, 1, 1, 15, 0)
    eng.on_fall(t0, 0.9)
    eng.user_ok(t0 + timedelta(seconds=20))
    eng.tick(t0 + timedelta(minutes=5))
    assert not any(a.level == "urgent" for a in eng.log)


def test_checkin_escalates_then_cooldown():
    eng = AlertEngine(notifiers=[], checkin_timeout_min=30, cooldown_min=60)
    t0 = datetime(2026, 1, 1, 13, 0)
    a = {"level": "checkin", "reason": "test"}
    eng.on_activity(t0, a)
    eng.on_activity(t0 + timedelta(minutes=10), a)  # still pending: not repeated
    assert sum(x.level == "checkin" for x in eng.log) == 1
    eng.tick(t0 + timedelta(minutes=30))
    assert sum(x.level == "caregiver" for x in eng.log) == 1
    eng.on_activity(t0 + timedelta(minutes=40), a)  # within cooldown
    assert sum(x.level == "checkin" for x in eng.log) == 1


def test_training_end_to_end(tmp_path):
    from src.train_fall import main

    metrics = main(["--synthetic", "--n-estimators", "20", "--folds", "3",
                    "--results-dir", str(tmp_path / "res"), "--models-dir", str(tmp_path / "models")])
    assert len(metrics) == 2
    assert (tmp_path / "models" / "fall_model_synthetic.joblib").exists()
    assert (tmp_path / "res" / "synthetic" / "confusion_matrix.png").exists()


def test_one_escalation_per_inactivity_episode():
    eng = AlertEngine(notifiers=[], cooldown_min=60)
    t0 = datetime(2026, 1, 1, 12, 0)
    for h in range(6):
        eng.on_activity(t0 + timedelta(hours=h), {"level": "caregiver", "reason": "test"})
    assert sum(x.level == "caregiver" for x in eng.log) == 1
    eng.on_activity(t0 + timedelta(hours=7), {"level": "ok"})
    eng.on_activity(t0 + timedelta(hours=9), {"level": "caregiver", "reason": "new episode"})
    assert sum(x.level == "caregiver" for x in eng.log) == 2

# CareWatch: Fall and Inactivity Detection with Tiered Alerts

Code and evaluation scripts for detecting falls and unusual inactivity from wearable data, and for routing alerts to the person, a caregiver and family.

> **Note:** This is experimental research code built on public datasets. It is intended for reproducibility and benchmarking, not for clinical or real-world deployment.

---

### Motivation

Fall detectors and step trackers usually rely on fixed thresholds. Two problems with that:

- What counts as low activity differs between people, so one threshold produces false alerts for some and misses for others.
- Frequent false alerts lead caregivers to ignore them.

This repo tests two things: (1) whether a feature-based classifier beats a single acceleration threshold for fall detection, and (2) whether comparing a person to their own recent days reduces false inactivity alerts compared to a population baseline.

---

### Pipeline Overview

```text
[SisFall raw .txt, 200 Hz]              [Fitbit hourlySteps_merged.csv]
        │                                         │
        ▼                                         ▼
[Unit conversion + 50 Hz downsample]    [Hourly matrix per user]
        │                                         │   ──► Drops days with missing hours or <500 steps
        ▼                                         ▼
[3 s windows, 1 s step, 12 features]    [Cumulative steps vs last 14 days (median/MAD)]
        │                                         │   ──► + rule: ≥2 h without steps in usually active hours
        ▼                                         ▼
[Random Forest, 300 trees]              [Level: ok / check-in / caregiver]
        │                                         │
        └──────────────────┬──────────────────────┘
                           ▼
                    [Alert engine]  ──► 60 s cancel window for falls, 30 min check-in timeout,
                                        one caregiver alert per inactive period
```

---

### Datasets & Preprocessing

**SisFall** (Sucerquia et al., 2017): waist-worn accelerometer and gyroscope, 23 young and 15 older participants.
* Kaggle copy used: 4,700 files. 5 duplicate trial files removed, 4,500 trials loaded.
* Only the ADXL345 accelerometer and ITG3200 gyroscope columns are used.
* Labels: all windows from daily-activity trials are negatives. From fall trials, only windows containing the impact (peak acceleration) are kept as positives. This gives 51,931 windows, 5,393 of them falls.
* Splits: 5-fold `GroupKFold` by participant. No participant appears in both train and test (checked with an assert in `train_fall.py`).

**Fitbit Fitness Tracker Data** (Furberg et al., 2016; Kaggle upload by Möbius): 46,008 hourly step rows from 35 users across both export periods. Duplicate hours are dropped.
* A day is used only if all 24 hours are present and it has at least 500 steps (to drop non-wear days).
* Users need at least 7 valid past days before scoring, so 33 users and 1,380 days are scored.
* Inactivity is simulated by zeroing all steps from a random hour between 10:00 and 15:00 on real days.

Raw data is not hosted in this repo. See `data/README.md`.

---

### Main Results

**Fall detection** (5-fold cross-validation by participant, 4,500 trials)

| Method | Falls detected (trial level) | Activity trials with a false alarm | False alarms / hour | Young | Older |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Threshold (4.30 g, tuned per fold) | 0.675 | 0.071 | 18.0 | 24.3 | 6.0 |
| Random Forest (12 features) | 0.989 | 0.041 | 9.6 | 12.1 | 4.8 |

Window level, Random Forest: recall 0.966, precision 0.970, F1 0.968 (threshold: 0.675 / 0.665 / 0.670).

**Inactivity detection** (33 users, 1,380 days)

| Baseline | Normal days with an alert | Inactivity detected | Median delay |
| :--- | :---: | :---: | :---: |
| Population (other users' days) | 0.289 | 1.000 | 2 h |
| Personal (own last 14 days) | 0.193 | 0.978 | 2 h |

Detection is counted only on days with no false alert, so alerts that would have fired anyway are not credited.

#### Observed Failure Modes (What Didn't Work)
* **False alarm rate per hour is high (9.6).** SisFall activity recordings are short and dense with jogging, jumping and stumbling, so this likely overstates everyday rates, but it has not been tested on continuous real-life data.
* **Older-adult falls can't really be evaluated.** Only one older participant (SE06) performed falls, so fall detection on older adults rests on one person. Their lower false-alarm rate is also partly because they skipped the most intense activities.
* **19.3% of normal days still trigger an alert** with the personal baseline. Part of this is likely tracker non-wear (charging, showering), which looks the same as no movement in hourly step data.
* **Personalization did not improve detection.** Both baselines catch nearly all simulated inactivity at a 2 h median delay. The gain is only in fewer false alerts.
* **Thresholds are untuned.** The z-score cutoffs (−2.5 / −3.5) and the 2 h / 3 h inactivity rules are initial values.

---

### Demo

```bash
python -m src.simulate --sisfall-dir <sisfall> --fitbit-dir <fitbit> --fall-at 15:20 --inactive-from 11
```

```text
[13:00] CHECKIN   -> person: Are you okay? (no steps for 2 h when usually active)
[13:30] CAREGIVER -> caregiver: No response to check-in. Please check on them.
[15:20] INFO      -> log only: Possible fall (model confidence 99%). Waiting 60 s for 'I'm okay'.
[15:21] URGENT    -> caregiver, family: Fall detected and no response. Contact them or send help now.
```

The demo combines step data and a fall recording from different people. The fall recording was in the final model's training data, so the 99% is illustrative only.

---

### Reproducing the Results

**Environment:** Kaggle notebook, CPU only. Python 3, scikit-learn, pandas, numpy, matplotlib.

```bash
git clone https://github.com/j-joshna/carewatch.git
cd carewatch
pip install -r requirements.txt
python -m pytest -q        # runs on small generated files, no downloads needed
```

Run training and evaluation:
```bash
python -m src.train_fall --data-dir <sisfall folder>
python -m src.baseline --data-dir <fitbit folder>
```
Metrics are written to `results/fall_metrics.csv` and `results/baseline_metrics.csv`, with per-day details in `results/baseline_details.csv`. Random seed is fixed at 42.

---

### Repository Structure
```text
├── data/                  # Local data directory (gitignored), see data/README.md
├── results/               # Metrics CSVs and figures
├── src/
│   ├── data_sisfall.py    # File parsing, unit conversion, downsampling, deduplication
│   ├── features.py        # Sliding windows and 12 window features
│   ├── train_fall.py      # Grouped CV, Random Forest vs threshold, final model
│   ├── data_fitbit.py     # Hourly steps loading and valid-day filter
│   ├── baseline.py        # Personal/population baseline and evaluation
│   ├── alerts.py          # Alert levels, escalation, cooldown, Telegram option
│   ├── simulate.py        # Replays one day end to end
│   └── synthetic.py       # Generated files in dataset formats, used by tests only
├── tests/
│   └── test_pipeline.py
└── requirements.txt
```

---

### References
- Sucerquia, A., López, J. D., & Vargas-Bonilla, J. F. (2017). SisFall: A Fall and Movement Dataset. *Sensors*, 17(1), 198.
- Furberg, R., Brinton, J., Keating, M., & Ortiz, A. (2016). Crowd-sourced Fitbit datasets 03.12.2016–05.12.2016. Zenodo.

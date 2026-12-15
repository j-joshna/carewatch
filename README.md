# CareWatch: Remote Health Monitoring for Aging Parents

Detecting falls and unusual inactivity from wearable sensor data, and alerting caregivers and family members in a way they will actually trust.

## Motivation

Many adult children live and work far from their aging parents. The next generation of older adults (people turning 60–65 now) are comfortable with smartphones and wearables, which makes remote monitoring that respects their independence realistic.

Existing devices already detect falls or count steps. Three problems remain open:

- **"Normal" is personal.** 2,000 steps by noon may be fine for one person and a warning sign for another. Fixed thresholds miss that.
- **False alarms erode trust.** If families get too many alerts, they stop responding.
- **Distance changes who responds.** A family member in another city can't run over, so escalation has to go through the person and a local caregiver first.

This project explores those three problems with public datasets.

## What it does

| Component | Question it answers | Data |
|---|---|---|
| Fall detection | Did a fall just happen? | SisFall (waist-worn accelerometer and gyroscope, 38 participants incl. older adults) |
| Personal baseline | Is today unusual *for this person*? | Fitbit Fitness Tracker Data (Kaggle), hourly steps |
| Alert engine | Who should be told, when, and how urgently? | Replays a real day through the pipeline |

## Repository structure

```
carewatch/
├── data/                 # datasets go here (not committed), see data/README.md
├── models/               # trained model (not committed)
├── results/              # metrics tables and figures
├── src/
│   ├── config.py         # paths and constants
│   ├── data_sisfall.py   # reads SisFall files, converts to g and deg/s, 200 -> 50 Hz
│   ├── features.py       # 3 s sliding windows and 12 signal features
│   ├── train_fall.py     # trains and evaluates the fall detector
│   ├── data_fitbit.py    # reads hourly steps
│   ├── baseline.py       # personal baseline, anomaly scoring and evaluation
│   ├── alerts.py         # alert levels, escalation, cooldowns, Telegram option
│   ├── simulate.py       # replays one day through the full pipeline
│   └── synthetic.py      # small fake data in the same formats, for tests only
├── tests/                # automated checks (pytest)
├── requirements.txt
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # checks everything works, no downloads needed
```

With the datasets in `data/` (see `data/README.md`):

```bash
python -m src.train_fall                  # fall detector: metrics + figures in results/
python -m src.baseline                    # personal vs population baseline
python -m src.simulate --fall-at 15:20 --inactive-from 11
python -m src.simulate --fall-at 15:20 --responds   # person presses "I'm okay"
```

Every script also accepts `--synthetic` to run on generated data. Those numbers only show that the code runs and are not results.

## Method

### 1. Fall detection
- Signals are converted to physical units, downsampled to 50 Hz, and cut into 3 s windows with a 1 s step.
- 12 features per window: peak and minimum acceleration (impact and free fall), spread, jerk, rotation speed, body tilt change, and stillness after the impact.
- Fall trials contribute only the windows that contain the impact. The walking before a fall and lying after it are not falls on their own.
- **Subject-wise cross-validation** (GroupKFold): nobody in the test set appears in training, so results reflect performance on new people.
- Random Forest is compared with a single acceleration threshold tuned on the training folds.
- Reported metrics: falls detected, false alarms per hour of normal activity, separately for young and older participants.

### 2. Personal activity baseline
- For each person, today's cumulative steps at each hour are compared with the same hour over their last 14 valid days (robust z-score using median and MAD).
- A second rule catches several hours in a row with zero steps at times the person is usually active.
- Days with missing hours or under 500 steps (tracker not worn) are excluded from the baseline.
- **Evaluation:** real days test false alerts. Copies of real days with all activity removed from a random hour (10:00–15:00) test detection and delay. The same method using other people's data (a population baseline) is the comparison.

### 3. Alert engine
| Level | Trigger | Who is told |
|---|---|---|
| Info | Fall suspected, waiting for response | Log only |
| Check-in | Activity well below personal normal, or 2 h with no steps | The person ("Are you okay?") |
| Caregiver | No response in 30 min, or 3 h with no steps | Local caregiver |
| Urgent | Fall detected and not cancelled within 60 s | Caregiver and family member |

- One inactivity episode escalates to the caregiver once, not every hour.
- Repeated alerts of the same kind are held back for 60 minutes. Urgent alerts never are.
- Optional Telegram alerts: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` environment variables.

## Results

_Fill in from `results/fall_metrics.csv` and `results/baseline_metrics.csv` after running on the real datasets._

**Fall detection (subject-wise CV)**

| Detector | Falls detected | False alarms / hour (young) | False alarms / hour (older) |
|---|---|---|---|
| Random Forest | | | |
| Threshold | | | |

**Inactivity detection**

| Baseline | False alert rate (normal days) | Anomalies detected | Median delay (h) |
|---|---|---|---|
| Personal | | | |
| Population | | | |

Figures: `results/confusion_matrix.png`, `results/feature_importance.png`, `results/baseline_example.png`, `results/alert_timeline.png`.

## Limitations

- SisFall falls were performed by volunteers on mats, mostly young adults; real falls in older adults may look different.
- The Fitbit data covers a small group of adults over about two months, not older adults specifically.
- Inactivity anomalies are simulated by removing activity from real days; real emergencies may look different.
- The fall and step data come from different people, so the simulator combines them for demonstration only.

## Future work

- Study with older adults and their remote family members on alert preferences and privacy.
- Combine more signals (heart rate, sleep, phone use) for a richer picture of "normal".
- Adapt escalation for families where children live in another city or country.

## References

- Sucerquia, A., López, J. D., & Vargas-Bonilla, J. F. (2017). SisFall: A Fall and Movement Dataset. *Sensors*, 17(1), 198.
- Furberg, R., Brinton, J., Keating, M., & Ortiz, A. (2016). Crowd-sourced Fitbit datasets 03.12.2016–05.12.2016. Zenodo.

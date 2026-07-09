# Disaster Tweet Triage: Confidence-Calibrated Humanitarian Classification

A classifier for disaster-response tweets that doesn't just predict a
category — it tells you when to trust that prediction. Built for AIPI 540
(Duke University).

## Problem

During disasters, humanitarian organizations are flooded with social media
posts and need to quickly identify which ones require urgent action (injured
people, infrastructure damage, rescue requests) versus which are lower
priority (sympathy, general commentary). Prior work on the HumAID dataset
has focused on maximizing classification accuracy. This project asks a
different, more operationally relevant question: **when should the model's
prediction be trusted enough to auto-route a tweet, and when should it be
flagged for human review?**

## Novel contribution

A confidence-calibrated triage layer on top of a fine-tuned tweet classifier,
evaluated on:
1. Standard accuracy/macro F1 (comparable to prior HumAID benchmarks)
2. Calibration quality (Expected Calibration Error) — does confidence
   actually track correctness?
3. Accuracy/coverage tradeoff — how much of the tweet stream can be safely
   auto-classified at a given confidence threshold?
4. Generalization under distribution shift — trained on wind/water disaster
   events, tested on unseen earthquake events, checking whether the model
   stays *honestly* uncertain rather than confidently wrong on a disaster
   type it's never seen.

## Results so far

| Tier | Model | Macro F1 | Accuracy |
|---|---|---|---|
| 1 | Naive baseline (majority class) | 0.044 | 0.28 |
| 2 | TF-IDF + Logistic Regression | 0.695 | 0.73 |
| 3 | DistilBERT (uncalibrated) | 0.746 | 0.78 |

Calibration (Tier 3): raw ECE 0.093 → calibrated ECE 0.074 (temperature =
1.115, a ~20% relative improvement). See `data/outputs/` for the full
coverage/accuracy curve and confusion matrix once generated.

Cross-event distribution-shift results: see `data/outputs/cross_event_results.csv`
after running `scripts/cross_event_experiment.py`.

## Data

[HumAID](https://crisisnlp.qcri.org/humaid_dataset) — 77,196 human-annotated
tweets across 19 disaster events (2016–2019), 11 humanitarian categories
(10 observed in practice across the events used here). Use the
**event-wise** downloads (not "All Combined" or "Event type" — those ship
tweet IDs only, no text, requiring X API rehydration).

**Data is not included in this repository.** Per HumAID's terms of use,
raw tweet content must stay confidential — only tweet IDs may be shared
publicly. `data/raw/` and `data/processed/` are gitignored accordingly.

## Setup

```bash
pip install -r requirements.txt --break-system-packages

# 1. Download both event-wise tarballs from
#    https://crisisnlp.qcri.org/humaid_dataset (set1 + set2)
# 2. Extract all .tsv files directly into data/raw/
#    (flatten any subfolders — filenames like
#    {event}_{train|dev|test}.tsv are all the loader needs)
```

## Run order

The simplest path is the pipeline runner:
```bash
python main.py --pipeline full      # everything, in order
python main.py --pipeline load_data
python main.py --pipeline train     # baselines + DistilBERT
python main.py --pipeline evaluate  # confusion matrix + error analysis
python main.py --pipeline experiment  # coverage curve + cross-event experiment
python main.py --pipeline serve     # runs the app locally against your trained model
```

Or run each script individually if you want more control:
```bash
python scripts/load_humaid.py            # combine all event TSVs → data/processed/
python scripts/baselines.py              # Tiers 1 & 2 (naive + classical ML)
python scripts/train_deep.py             # Tier 3 (DistilBERT + calibration)
python scripts/plot_confusion_matrix.py  # confusion matrix figure
python scripts/error_analysis.py         # pulls misclassified examples for error analysis
python scripts/experiments.py            # accuracy/coverage tradeoff curve
python scripts/cross_event_experiment.py # required experiment: distribution-shift test
```

`scripts/train_deep.py` uses Apple Silicon (`mps`) or CUDA automatically if
available, falling back to CPU. On an M-series Mac, prefix with
`PYTORCH_ENABLE_MPS_FALLBACK=1` if you hit an unsupported-op error, and
consider `caffeinate -i` to prevent the process from being interrupted by
sleep during long training runs.

If `models/label_classes.npy` ever goes missing (e.g. accidental deletion —
**don't re-extract a fresh copy of this repo over an existing one, it will
wipe your trained model and outputs**), `scripts/plot_confusion_matrix.py`
and `scripts/error_analysis.py` both fall back to a hardcoded class list
safely, since `LabelEncoder`'s alphabetical ordering is deterministic.

`scripts/regenerate_outputs.py` recomputes calibrated predictions from an
already-trained model without retraining, useful for recovering from partial
data loss.

## Repo structure

```
├── README.md
├── requirements.txt
├── main.py                        <- pipeline runner (load_data/train/evaluate/experiment/serve)
├── scripts/
│   ├── load_humaid.py            <- combine event-wise TSVs into one dataset
│   ├── build_features.py         <- shared text cleaning
│   ├── baselines.py              <- Tier 1 (naive) + Tier 2 (TF-IDF + LogReg)
│   ├── train_deep.py             <- Tier 3 (DistilBERT) + temperature-scaling calibration
│   ├── regenerate_outputs.py     <- recompute predictions from a saved model (no retrain)
│   ├── plot_confusion_matrix.py  <- confusion matrix figure
│   ├── error_analysis.py         <- pulls specific misclassified examples by confusion pair
│   ├── experiments.py            <- accuracy/coverage tradeoff curve
│   └── cross_event_experiment.py <- required experiment: train on wind/water events,
│                                     test on unseen earthquakes (accuracy + ECE)
├── models/                       <- trained model artifacts (gitignored)
├── data/
│   ├── raw/                      <- HumAID TSVs go here (gitignored, not redistributed)
│   ├── processed/                <- combined parquet (gitignored)
│   └── outputs/                  <- figures, CSVs, saved predictions (gitignored)
├── notebooks/                    <- exploration only, not graded
├── app/                          <- deployed inference app
└── .gitignore
```

## Models

| Tier | Approach | Rationale |
|---|---|---|
| Naive baseline | Majority-class predictor | Establishes the floor; makes the class-imbalance problem concrete |
| Classical ML | TF-IDF + Logistic Regression (balanced class weights) | Strong, fast, interpretable; also a second confidence-score reference point |
| Deep learning | Fine-tuned DistilBERT + temperature scaling | Contextual embeddings for short, informal, hashtag-heavy tweets; calibration layer makes confidence trustworthy for triage |

## App (deployed demo)

**Live at: https://humaid-triage.onrender.com**

Note: hosted on Render's free tier, which spins down after 15 minutes of
inactivity — the first request after idle time may take 30-50 seconds to
respond while it wakes back up.

The `app/` folder is the standalone deployment (dispatch-console styled UI,
not a bare Streamlit demo) — see `app/README.md` for deployment instructions
if redeploying.

## Attribution

Built on the HumAID dataset:
> Alam, F., Qazi, U., Imran, M., & Ofli, F. (2021). HumAID: Human-Annotated
> Disaster Incidents Data from Twitter. *ICWSM 2021*.

Calibration methodology follows Guo et al. (2017), "On Calibration of
Modern Neural Networks."

Per HumAID's terms of use, this project is for humanitarian-computing
research only; raw dataset contents are not redistributed in this repo.

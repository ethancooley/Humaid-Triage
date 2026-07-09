"""
Required experiment: cross-event generalization under distribution shift.

Trains ONE model on hurricanes/cyclones/wildfires/floods, then evaluates it
on two held-out sets:
  (a) in-distribution: a held-out test slice from the SAME event types used
      in training
  (b) out-of-distribution: earthquake events the model never saw during
      training at all

Reports accuracy, macro F1, AND Expected Calibration Error for both, since
the operationally important failure mode is a model that's wrong AND
confident on the unseen event type — not just a model that's less accurate.

Usage:
    python scripts/cross_event_experiment.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer

from build_features import load_processed
from train_deep import (
    DEVICE,
    MODEL_NAME,
    train_model,
    get_logits,
    fit_temperature,
    expected_calibration_error,
)

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Wind/water disasters used for training
TRAIN_EVENT_TYPES = [
    "hurricane_irma_2017",
    "hurricane_harvey_2017",
    "hurricane_maria_2017",
    "hurricane_matthew_2016",
    "cyclone_idai_2019",
    "canada_wildfires_2016",
    "greece_wildfires_2018",
    "maryland_floods_2018",
    "srilanka_floods_2017",
]

# Earthquakes — held out entirely, never seen during training
UNSEEN_EVENT_TYPES = [
    "kaikoura_earthquake_2016",
    "puebla_mexico_earthquake_2017",
    "ecuador_earthquake_2016",
    "italy_earthquake_aug_2016",
]


def report(name, labels, preds, probs, class_names):
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    ece = expected_calibration_error(probs, labels)
    print(f"\n=== {name} ===")
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))
    print(f"Accuracy: {acc:.3f}  Macro F1: {macro_f1:.3f}  ECE: {ece:.3f}")
    return {"name": name, "accuracy": acc, "macro_f1": macro_f1, "ece": ece, "n": len(labels)}


def main():
    df = load_processed()
    available = set(df["event"].unique())
    missing_train = [e for e in TRAIN_EVENT_TYPES if e not in available]
    missing_test = [e for e in UNSEEN_EVENT_TYPES if e not in available]
    if missing_train or missing_test:
        print(f"WARNING: missing events — train: {missing_train}, test: {missing_test}")
        print("Proceeding with whatever is available.")

    train_pool = df[df["event"].isin(TRAIN_EVENT_TYPES) & (df["split"] == "train")]
    in_dist_test = df[df["event"].isin(TRAIN_EVENT_TYPES) & (df["split"] == "test")]
    unseen_test = df[df["event"].isin(UNSEEN_EVENT_TYPES)]  # use all splits, none seen in training

    print(f"Training on: {sorted(train_pool['event'].unique())}")
    print(f"Training rows: {len(train_pool)}")
    print(f"In-distribution test rows: {len(in_dist_test)}")
    print(f"Unseen (earthquake) test rows: {len(unseen_test)}")

    # Fit label encoder on the FULL label set so unseen-event classes
    # (if any are missing from training) still decode correctly
    encoder = LabelEncoder()
    encoder.fit(df["class_label"])
    for split_df in (train_pool, in_dist_test, unseen_test):
        split_df["label_id"] = encoder.transform(split_df["class_label"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = train_model(train_pool, num_labels=len(encoder.classes_), tokenizer=tokenizer)

    # Fit temperature on a slice of in-distribution data (simulating a
    # realistic dev set you'd actually have at deployment time)
    calib_slice = in_dist_test.sample(frac=0.3, random_state=42)
    eval_slice = in_dist_test.drop(calib_slice.index)

    calib_logits = get_logits(model, calib_slice, tokenizer)
    temperature = fit_temperature(calib_logits, torch.tensor(calib_slice["label_id"].values))
    print(f"\nFitted temperature (on in-distribution calibration slice): {temperature:.3f}")

    results = []
    for name, split_df in [("In-distribution (held-out hurricanes/wildfires/floods)", eval_slice),
                            ("Out-of-distribution (unseen earthquakes)", unseen_test)]:
        logits = get_logits(model, split_df, tokenizer)
        labels = split_df["label_id"].values
        calibrated_probs = F.softmax(logits / temperature, dim=1).numpy()
        preds = calibrated_probs.argmax(axis=1)
        results.append(report(name, labels, preds, calibrated_probs, encoder.classes_))

    results_df = pd.DataFrame(results)
    out_path = OUTPUTS_DIR / "cross_event_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved summary to {out_path}")
    print(results_df.to_string(index=False))

    print(
        "\nInterpretation guide: if ECE on the unseen earthquakes is much "
        "higher than in-distribution, the model isn't just less accurate "
        "on new event types — it's actively overconfident about its wrong "
        "answers there, which is the more dangerous failure mode for a "
        "real triage deployment."
    )


if __name__ == "__main__":
    main()

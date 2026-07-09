"""
Coverage/accuracy tradeoff analysis: at increasing confidence thresholds,
what fraction of tweets can be safely auto-routed, and how accurate is the
model on that subset?

For the cross-event generalization experiment, see
scripts/cross_event_experiment.py instead.

Requires scripts/train_deep.py to have been run first (it saves the
calibrated test probabilities/labels this script consumes).

Usage:
    python scripts/experiments.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import numpy as np
import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"


def coverage_accuracy_curve(probs: np.ndarray, labels: np.ndarray, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.3, 1.0, 0.05)

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels)

    rows = []
    for t in thresholds:
        mask = confidences >= t
        coverage = mask.mean()
        acc = correct[mask].mean() if mask.sum() > 0 else np.nan
        rows.append({
            "threshold": round(float(t), 2),
            "coverage": round(float(coverage), 3),
            "accuracy_on_covered": round(float(acc), 3) if not np.isnan(acc) else None,
        })

    result = pd.DataFrame(rows)
    out_path = OUTPUTS_DIR / "coverage_accuracy_curve.csv"
    result.to_csv(out_path, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved to {out_path}")
    return result


def main():
    probs_path = OUTPUTS_DIR / "test_probs_calibrated.npy"
    labels_path = OUTPUTS_DIR / "test_labels.npy"
    if not probs_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Missing {probs_path} or {labels_path}. Run scripts/train_deep.py "
            "first — it saves these automatically."
        )
    probs = np.load(probs_path)
    labels = np.load(labels_path)
    coverage_accuracy_curve(probs, labels)


if __name__ == "__main__":
    main()

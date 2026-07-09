"""
Pulls specific misclassified tweet examples for the report's Error
Analysis section, targeting the confusion pairs the confusion matrix
revealed as most significant.

Requires scripts/train_deep.py to have been run (uses its saved
calibrated probs/labels) plus the original processed dataframe (for
tweet text, which the saved probs/labels arrays don't include).

Usage:
    python scripts/error_analysis.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import numpy as np
import pandas as pd

from build_features import load_processed
from plot_confusion_matrix import HUMAID_CLASSES_FALLBACK

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def get_class_names():
    path = MODELS_DIR / "label_classes.npy"
    if path.exists():
        return list(np.load(path, allow_pickle=True))
    print("WARNING: label_classes.npy missing, using hardcoded fallback.")
    return HUMAID_CLASSES_FALLBACK


def main():
    probs = np.load(OUTPUTS_DIR / "test_probs_calibrated.npy")
    saved_labels = np.load(OUTPUTS_DIR / "test_labels.npy")
    class_names = get_class_names()

    df = load_processed()
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if len(test_df) != len(saved_labels):
        raise ValueError(
            f"Row count mismatch: test_df has {len(test_df)} rows but "
            f"saved labels has {len(saved_labels)}. Make sure this is the "
            "SAME test set that train_deep.py evaluated on (same data/raw/ "
            "contents), or these won't line up."
        )
    # sanity check the label alignment before trusting text-to-prediction mapping
    label_to_id = {name: i for i, name in enumerate(class_names)}
    expected_ids = test_df["class_label"].map(label_to_id).values
    if not np.array_equal(expected_ids, saved_labels):
        raise ValueError(
            "Label alignment check FAILED — test_df's true labels don't match "
            "the saved test_labels.npy. Do not trust example extraction until "
            "this is resolved (likely means data/raw/ contents changed since "
            "training, or class_names ordering is wrong)."
        )

    preds = probs.argmax(axis=1)
    confidences = probs.max(axis=1)

    test_df = test_df.copy()
    test_df["true_label"] = [class_names[i] for i in saved_labels]
    test_df["pred_label"] = [class_names[i] for i in preds]
    test_df["confidence"] = confidences
    test_df["correct"] = saved_labels == preds

    # Target pairs flagged by the confusion matrix as most significant
    target_pairs = [
        ("not_humanitarian", "other_relevant_information"),
        ("other_relevant_information", "not_humanitarian"),
        ("requests_or_urgent_needs", "other_relevant_information"),
        ("caution_and_advice", "other_relevant_information"),
    ]

    print("=" * 100)
    for true_label, pred_label in target_pairs:
        subset = test_df[
            (test_df["true_label"] == true_label) & (test_df["pred_label"] == pred_label)
        ].sort_values("confidence", ascending=False)

        print(f"\n--- True: {true_label}  |  Predicted: {pred_label}  ({len(subset)} examples) ---")
        for _, row in subset.head(3).iterrows():
            print(f"  [conf={row['confidence']:.3f}] {row['tweet_text']!r}")

    print("\n" + "=" * 100)
    print("\nAlso pulling highest-confidence errors overall (candidates for the 'high-confidence, wrong' example):")
    wrong = test_df[~test_df["correct"]].sort_values("confidence", ascending=False)
    for _, row in wrong.head(5).iterrows():
        print(f"  [conf={row['confidence']:.3f}] true={row['true_label']} pred={row['pred_label']}  {row['tweet_text']!r}")

    out_path = OUTPUTS_DIR / "error_analysis_candidates.csv"
    test_df[~test_df["correct"]].sort_values("confidence", ascending=False).to_csv(out_path, index=False)
    print(f"\nSaved all misclassified examples to {out_path}")
    print("Pick your 5 from the printed candidates above, or browse the full CSV.")


if __name__ == "__main__":
    main()

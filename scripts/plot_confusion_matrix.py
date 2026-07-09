"""
Generates a confusion matrix figure from the saved calibrated test
predictions. Run after scripts/train_deep.py.

Usage:
    python scripts/plot_confusion_matrix.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Fallback in case models/label_classes.npy is missing (e.g. accidentally
# cleared) — this is the fixed HumAID category list in the alphabetical
# order LabelEncoder always produces, so it's safe to hardcode.
HUMAID_CLASSES_FALLBACK = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]


def main():
    probs = np.load(OUTPUTS_DIR / "test_probs_calibrated.npy")
    labels = np.load(OUTPUTS_DIR / "test_labels.npy")

    label_classes_path = MODELS_DIR / "label_classes.npy"
    if label_classes_path.exists():
        class_names = np.load(label_classes_path, allow_pickle=True)
    else:
        print(f"WARNING: {label_classes_path} not found — using hardcoded fallback class list.")
        n_classes = probs.shape[1]
        if n_classes != len(HUMAID_CLASSES_FALLBACK):
            raise ValueError(
                f"probs has {n_classes} classes but fallback list has "
                f"{len(HUMAID_CLASSES_FALLBACK)} — this dataset doesn't match "
                "the standard 10-class HumAID setup, can't safely guess names."
            )
        class_names = np.array(HUMAID_CLASSES_FALLBACK)

    preds = probs.argmax(axis=1)
    cm = confusion_matrix(labels, preds, normalize="true")

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)

    short_names = [n.replace("_", " ") for n in class_names]
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (row-normalized), Tier 3 Calibrated")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i, j]
            if val > 0.02:  # skip near-zero cells for readability
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                         color="white" if val > 0.5 else "black", fontsize=7)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = OUTPUTS_DIR / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved to {out_path}")
    print("\nSend this file back to continue filling in the report.")


if __name__ == "__main__":
    main()

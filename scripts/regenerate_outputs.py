"""
Regenerates data/outputs/test_probs_calibrated.npy and test_labels.npy
from an ALREADY-TRAINED model saved in models/distilbert_humaid — no
retraining needed. Use this if you trained with an older version of
train_deep.py that didn't save these automatically.

Usage:
    python scripts/regenerate_outputs.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from build_features import load_processed
from train_deep import get_logits, DEVICE

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    model_path = MODELS_DIR / "distilbert_humaid"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved model at {model_path}. Run scripts/train_deep.py first."
        )

    print("Loading saved model and tokenizer...")
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print(f"Using device: {DEVICE}")

    label_classes = np.load(MODELS_DIR / "label_classes.npy", allow_pickle=True)
    with open(MODELS_DIR / "temperature.txt") as f:
        temperature = float(f.read().strip())
    print(f"Loaded temperature: {temperature:.3f}")

    df = load_processed()
    encoder = LabelEncoder()
    encoder.classes_ = label_classes
    df["label_id"] = encoder.transform(df["class_label"])
    test_df = df[df["split"] == "test"]

    print(f"Running inference on {len(test_df)} test examples...")
    logits = get_logits(model, test_df, tokenizer)
    calibrated_probs = F.softmax(logits / temperature, dim=1).numpy()

    np.save(OUTPUTS_DIR / "test_probs_calibrated.npy", calibrated_probs)
    np.save(OUTPUTS_DIR / "test_labels.npy", test_df["label_id"].values)
    print(f"Saved to {OUTPUTS_DIR}")
    print("Now run: python scripts/experiments.py")


if __name__ == "__main__":
    main()

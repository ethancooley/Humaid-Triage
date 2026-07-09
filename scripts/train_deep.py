"""
Tier 3: fine-tuned transformer + temperature-scaling calibration.

NOTE: downloads pretrained DistilBERT weights from Hugging Face on first
run, so it needs real internet access — run this on your own machine,
not in a restricted sandbox.

Usage:
    python scripts/train_deep.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from build_features import load_processed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"  # swap for "vinai/bertweet-base" if you want tweet-pretrained weights
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 4
LR = 2e-5
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True, max_length=MAX_LEN
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def train_model(train_df, num_labels, tokenizer, epochs=EPOCHS):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels
    ).to(DEVICE)

    train_ds = TweetDataset(train_df["clean_text"], train_df["label_id"].values, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for step, batch in enumerate(progress):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            if step % 20 == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")
        print(f"Epoch {epoch + 1}/{epochs}  avg loss: {epoch_loss / len(train_loader):.4f}")

    return model


@torch.no_grad()
def get_logits(model, df, tokenizer):
    model.eval()
    ds = TweetDataset(df["clean_text"], df["label_id"].values, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE)
    all_logits = []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}
        logits = model(**batch).logits
        all_logits.append(logits.cpu())
    return torch.cat(all_logits)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Single-parameter temperature scaling (Guo et al. 2017)."""
    temperature = torch.ones(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return temperature.item()


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / len(confidences)) * abs(bin_acc - bin_conf)
    return ece


def main():
    print(f"Using device: {DEVICE}")
    df = load_processed()
    encoder = LabelEncoder()
    df["label_id"] = encoder.fit_transform(df["class_label"])

    train_df = df[df["split"] == "train"]
    dev_df = df[df["split"] == "dev"]
    test_df = df[df["split"] == "test"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = train_model(train_df, num_labels=len(encoder.classes_), tokenizer=tokenizer)

    # Raw (uncalibrated) evaluation
    test_logits = get_logits(model, test_df, tokenizer)
    test_labels = torch.tensor(test_df["label_id"].values)
    raw_probs = F.softmax(test_logits, dim=1).numpy()
    raw_preds = raw_probs.argmax(axis=1)

    print("\n=== Tier 3: DistilBERT (uncalibrated) ===")
    print(classification_report(
        test_df["label_id"], raw_preds, target_names=encoder.classes_, zero_division=0
    ))
    macro_f1 = f1_score(test_df["label_id"], raw_preds, average="macro", zero_division=0)
    raw_ece = expected_calibration_error(raw_probs, test_df["label_id"].values)
    print(f"Macro F1: {macro_f1:.3f}")
    print(f"Expected Calibration Error (raw): {raw_ece:.3f}")

    # Fit temperature on dev set, apply to test set
    dev_logits = get_logits(model, dev_df, tokenizer)
    dev_labels = torch.tensor(dev_df["label_id"].values)
    temperature = fit_temperature(dev_logits, dev_labels)
    print(f"\nFitted temperature: {temperature:.3f}")

    calibrated_probs = F.softmax(test_logits / temperature, dim=1).numpy()
    calibrated_ece = expected_calibration_error(calibrated_probs, test_df["label_id"].values)
    print(f"Expected Calibration Error (calibrated): {calibrated_ece:.3f}")
    print(f"ECE improvement: {raw_ece - calibrated_ece:+.3f}")

    # Save everything needed for the app + coverage/accuracy analysis
    model.save_pretrained(MODELS_DIR / "distilbert_humaid")
    tokenizer.save_pretrained(MODELS_DIR / "distilbert_humaid")
    np.save(MODELS_DIR / "label_classes.npy", encoder.classes_)
    with open(MODELS_DIR / "temperature.txt", "w") as f:
        f.write(str(temperature))

    OUTPUTS_DIR = MODELS_DIR.parent / "data" / "outputs"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUTS_DIR / "test_probs_calibrated.npy", calibrated_probs)
    np.save(OUTPUTS_DIR / "test_labels.npy", test_df["label_id"].values)
    print(f"\nSaved model + calibration temperature to {MODELS_DIR}")
    print(f"Saved calibrated test probs/labels to {OUTPUTS_DIR} (for coverage analysis)")


if __name__ == "__main__":
    main()

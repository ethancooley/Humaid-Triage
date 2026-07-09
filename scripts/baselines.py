"""
Tier 1: naive baseline (majority class)
Tier 2: classical ML (TF-IDF + Logistic Regression)

Usage:
    python scripts/baselines.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from build_features import load_processed

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_splits(df: pd.DataFrame):
    train = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]
    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            "Missing train/test rows. Make sure data/raw/ contains the "
            "*_train.tsv and *_test.tsv files, not just *_dev.tsv."
        )
    return train, dev, test


def run_naive_baseline(train, test):
    print("\n=== Tier 1: Naive baseline (majority class) ===")
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(train[["clean_text"]], train["class_label"])
    preds = clf.predict(test[["clean_text"]])

    print(classification_report(test["class_label"], preds, zero_division=0))
    macro_f1 = f1_score(test["class_label"], preds, average="macro", zero_division=0)
    print(f"Macro F1: {macro_f1:.3f}  <- this is the number to beat")
    return macro_f1


def run_classical_ml(train, dev, test):
    print("\n=== Tier 2: Classical ML (TF-IDF + Logistic Regression) ===")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10_000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",  # counteract the imbalance we already saw
        )),
    ])

    pipeline.fit(train["clean_text"], train["class_label"])

    dev_preds = pipeline.predict(dev["clean_text"])
    print("\n-- Dev set --")
    print(classification_report(dev["class_label"], dev_preds, zero_division=0))

    test_preds = pipeline.predict(test["clean_text"])
    print("\n-- Test set --")
    print(classification_report(test["class_label"], test_preds, zero_division=0))
    macro_f1 = f1_score(test["class_label"], test_preds, average="macro", zero_division=0)
    print(f"Macro F1: {macro_f1:.3f}")

    joblib.dump(pipeline, MODELS_DIR / "tfidf_logreg.joblib")
    print(f"Saved model to {MODELS_DIR / 'tfidf_logreg.joblib'}")
    return macro_f1


def main():
    df = load_processed()
    train, dev, test = get_splits(df)
    print(f"Train: {len(train)}  Dev: {len(dev)}  Test: {len(test)}")

    naive_f1 = run_naive_baseline(train, test)
    classical_f1 = run_classical_ml(train, dev, test)

    print("\n=== Summary ===")
    print(f"Naive baseline macro F1:  {naive_f1:.3f}")
    print(f"Classical ML macro F1:    {classical_f1:.3f}")
    print(f"Improvement:              {classical_f1 - naive_f1:+.3f}")


if __name__ == "__main__":
    main()

"""
Shared text preprocessing and feature extraction for all three model tiers.
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


import re
from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@\w+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    """Light cleaning: strip URLs/mentions, normalize whitespace.

    Deliberately keeps hashtags and punctuation — hashtags carry real
    signal for disaster classification (#FortMcMurray, #evacuate, etc.)
    and stripping them would throw away useful features.
    """
    text = URL_RE.sub("", text)
    text = MENTION_RE.sub("", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_processed(path: Path = None) -> pd.DataFrame:
    path = path or PROCESSED_DIR / "humaid_combined.parquet"
    df = pd.read_parquet(path)
    df["clean_text"] = df["tweet_text"].astype(str).apply(clean_tweet)
    return df


if __name__ == "__main__":
    df = load_processed()
    print(df[["tweet_text", "clean_text", "class_label"]].head(10).to_string())

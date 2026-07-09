"""
Load and combine the HumAID event-wise TSV files.

Expects files named like `{event_name}_{split}.tsv` (e.g.
`canada_wildfires_2016_dev.tsv`) sitting directly in data/raw/, with
columns: tweet_id, tweet_text, class_label.

Download both event-wise sets (set1: 47,868 tweets, set2: 29,328 tweets)
from https://crisisnlp.qcri.org/humaid_dataset, extract everything into
data/raw/, then run:

    python scripts/load_humaid.py
"""
# AI Assistance Attribution:
#     Portions of this project were developed with the assistance of Claude (Anthropic).
#     https://claude.ai


import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# HumAID's actual dev/test/train naming — matches "..._train.tsv",
# "..._dev.tsv", "..._test.tsv" at the end of the filename.
SPLIT_PATTERN = re.compile(r"_(train|dev|test)\.tsv$")


def parse_filename(path: Path) -> tuple[str, str]:
    """Extract (event_name, split) from a HumAID event-wise filename."""
    match = SPLIT_PATTERN.search(path.name)
    if not match:
        raise ValueError(f"Unrecognized filename pattern: {path.name}")
    split = match.group(1)
    event = path.name[: match.start()]
    return event, split


def load_all_tsvs(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    tsv_files = sorted(raw_dir.glob("*.tsv"))
    if not tsv_files:
        raise FileNotFoundError(
            f"No .tsv files found in {raw_dir}. Extract the HumAID "
            "event-wise tarballs (set1 + set2) into this directory first."
        )

    frames = []
    skipped = []
    for path in tsv_files:
        try:
            event, split = parse_filename(path)
        except ValueError as exc:
            skipped.append((path.name, str(exc)))
            continue

        df = pd.read_csv(path, sep="\t", dtype={"tweet_id": str})
        expected_cols = {"tweet_id", "tweet_text", "class_label"}
        if not expected_cols.issubset(df.columns):
            skipped.append((path.name, f"missing columns, has: {list(df.columns)}"))
            continue

        df["event"] = event
        df["split"] = split
        frames.append(df)

    if skipped:
        print("Skipped files (check these manually):")
        for name, reason in skipped:
            print(f"  {name}: {reason}")

    if not frames:
        raise RuntimeError("No valid TSV files could be parsed.")

    combined = pd.concat(frames, ignore_index=True)
    # HumAID has some duplicate tweet IDs across event files in rare cases
    before = len(combined)
    combined = combined.drop_duplicates(subset="tweet_id")
    if len(combined) < before:
        print(f"Dropped {before - len(combined)} duplicate tweet_id rows")

    return combined


def summarize(df: pd.DataFrame) -> None:
    print(f"\nTotal tweets: {len(df):,}")
    print(f"Events: {df['event'].nunique()}")

    print("\nRows per split:")
    print(df["split"].value_counts())

    print("\nClass balance (class_label):")
    counts = df["class_label"].value_counts()
    pct = (counts / len(df) * 100).round(1)
    for label, count in counts.items():
        print(f"  {label:45s} {count:6,d}  ({pct[label]}%)")

    print("\nEvents included:")
    for event, n in df["event"].value_counts().items():
        print(f"  {event:35s} {n:6,d}")


def main() -> None:
    df = load_all_tsvs()
    out_path = PROCESSED_DIR / "humaid_combined.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved combined dataset to {out_path}")
    summarize(df)


if __name__ == "__main__":
    main()

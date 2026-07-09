"""
Disaster Tweet Triage — Main Entry Point
==========================================
Runs the full pipeline: load data → train (all 3 tiers) → evaluate →
experiment → serve.

AI Assistance Attribution:
    Portions of this project were developed with the assistance of Claude (Anthropic).
    https://claude.ai

Usage:
    # Run full pipeline
    python main.py --pipeline full

    # Individual steps
    python main.py --pipeline load_data
    python main.py --pipeline train
    python main.py --pipeline evaluate
    python main.py --pipeline experiment
    python main.py --pipeline serve
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


STEPS = {
    "load_data": [
        sys.executable, "scripts/load_humaid.py",
    ],
    "train_baselines": [
        sys.executable, "scripts/baselines.py",
    ],
    "train_deep": [
        sys.executable, "scripts/train_deep.py",
    ],
    "confusion_matrix": [
        sys.executable, "scripts/plot_confusion_matrix.py",
    ],
    "error_analysis": [
        sys.executable, "scripts/error_analysis.py",
    ],
    "coverage_experiment": [
        sys.executable, "scripts/experiments.py",
    ],
    "cross_event_experiment": [
        sys.executable, "scripts/cross_event_experiment.py",
    ],
    "serve": [
        "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload",
    ],
}


def run_step(name: str, cmd: list[str], cwd: str | None = None, env: dict | None = None) -> None:
    """
    Run a single pipeline step as a subprocess.

    Args:
        name: Human-readable step name for logging.
        cmd: Command list to pass to subprocess.run.
        cwd: Optional working directory override (used for serving the app).
        env: Optional environment variable overrides, merged with the
            current environment.

    Raises:
        SystemExit: If the subprocess returns a non-zero exit code.
    """
    print(f"\n{'='*50}")
    print(f"  STEP: {name}")
    print(f"{'='*50}")
    full_env = {**os.environ, **(env or {})}
    result = subprocess.run(cmd, cwd=cwd, env=full_env)
    if result.returncode != 0:
        print(f"\n  \u2717 Step '{name}' failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print(f"  \u2713 Step '{name}' complete")


def run_pipeline(pipeline: str) -> None:
    """
    Execute one or all pipeline steps.

    Args:
        pipeline: One of 'full', 'load_data', 'train', 'evaluate',
            'experiment', 'serve'.
    """
    # The deployed app lives in app/ and defaults to loading the model
    # from ./model_files relative to its own directory (see app/main.py) —
    # for local serving we point it at the already-trained model instead.
    serve_env = {
        "MODEL_SOURCE": "local",
        "MODEL_PATH": str(Path("../models/distilbert_humaid").resolve()),
    }

    if pipeline == "full":
        steps = [
            ("Load & combine HumAID data", STEPS["load_data"], None, None),
            ("Train naive baseline + classical ML", STEPS["train_baselines"], None, None),
            ("Train DistilBERT + calibration", STEPS["train_deep"], None, None),
            ("Generate confusion matrix", STEPS["confusion_matrix"], None, None),
            ("Pull error analysis examples", STEPS["error_analysis"], None, None),
            ("Run coverage/accuracy experiment", STEPS["coverage_experiment"], None, None),
            ("Run cross-event distribution-shift experiment", STEPS["cross_event_experiment"], None, None),
        ]
    elif pipeline == "load_data":
        steps = [("Load & combine HumAID data", STEPS["load_data"], None, None)]
    elif pipeline == "train":
        steps = [
            ("Train naive baseline + classical ML", STEPS["train_baselines"], None, None),
            ("Train DistilBERT + calibration", STEPS["train_deep"], None, None),
        ]
    elif pipeline == "evaluate":
        steps = [
            ("Generate confusion matrix", STEPS["confusion_matrix"], None, None),
            ("Pull error analysis examples", STEPS["error_analysis"], None, None),
        ]
    elif pipeline == "experiment":
        steps = [
            ("Run coverage/accuracy experiment", STEPS["coverage_experiment"], None, None),
            ("Run cross-event distribution-shift experiment", STEPS["cross_event_experiment"], None, None),
        ]
    elif pipeline == "serve":
        steps = [("Serve app", STEPS["serve"], "app", serve_env)]
    else:
        print(f"Unknown pipeline: {pipeline}")
        sys.exit(1)

    for name, cmd, cwd, env in steps:
        run_step(name, cmd, cwd=cwd, env=env)

    if pipeline != "serve":
        print(f"\n\u2713 Pipeline '{pipeline}' complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Disaster Tweet Triage \u2014 pipeline runner."
    )
    parser.add_argument(
        "--pipeline",
        choices=["full", "load_data", "train", "evaluate", "experiment", "serve"],
        default="full",
        help="Which pipeline stage to run (default: full)",
    )
    args = parser.parse_args()
    run_pipeline(args.pipeline)


if __name__ == "__main__":
    main()

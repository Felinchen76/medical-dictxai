"""Train the classifier and save a checkpoint.

Usage: uv run python scripts/train_model.py --config configs/model.yaml
"""

import argparse
from pathlib import Path

import yaml

from dictxai.training import PROJECT_ROOT, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "model.yaml")
    args = parser.parse_args()
    run_training(yaml.safe_load(args.config.read_text()))


if __name__ == "__main__":
    main()

"""CLI entry point for training NanoLM models from a YAML config.

Usage:
    python scripts/train.py --config configs/bigram.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from nanolm.data import load_encoded_splits
from nanolm.tokenizer import CharTokenizer
from nanolm.train import TrainConfig, train_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a NanoLM model from a YAML config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/cuda/cpu).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training steps.")
    parser.add_argument("--run-name", type=str, default=None, help="Override checkpoint run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig.from_yaml(args.config)
    if args.device is not None:
        config = replace(config, device=args.device)
    if args.max_steps is not None:
        config = replace(config, max_steps=args.max_steps)
    if args.run_name is not None:
        config = replace(config, run_name=args.run_name)

    data_dir = Path(config.data_dir)
    train_text = (data_dir / "train.txt").read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(train_text)
    splits = load_encoded_splits(data_dir, tokenizer)

    train_run(
        config=config,
        train_ids=splits.train,
        val_ids=splits.val,
        test_ids=splits.test,
        tokenizer=tokenizer,
    )


if __name__ == "__main__":
    main()

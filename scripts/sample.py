"""CLI entry point for sampling text from a trained NanoLM checkpoint.

Usage:
    python scripts/sample.py --checkpoint checkpoints/bigram/best.pt --prompt "Once upon a time"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from nanolm.models.base import LanguageModel
from nanolm.sampling import SamplingConfig, generate
from nanolm.train import load_checkpoint
from nanolm.utils import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a NanoLM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt file.")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Opening text.")
    parser.add_argument("--max-new-tokens", type=int, default=200, help="Tokens to generate.")
    parser.add_argument("--temperature", type=float, default=1.0, help="0.0 = greedy, >0 = sample.")
    parser.add_argument("--top-k", type=int, default=None, help="Keep only top-K logits.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus cumulative probability.")
    parser.add_argument("--min-p", type=float, default=0.0, help="Min-P threshold (0.0 disables).")
    parser.add_argument("--seed", type=int, default=42, help="Sampling RNG seed.")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of samples to print.")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto/cuda/mps/cpu).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, tokenizer, payload = load_checkpoint(args.checkpoint, device)
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.eos_id]

    print(
        f"Loaded {payload['model_type']} checkpoint on {device} "
        f"(val_loss={payload['metrics'].get('val_loss', float('nan')):.4f})\n"
        f"Decoding: temp={args.temperature}, top_k={args.top_k}, "
        f"top_p={args.top_p}, min_p={args.min_p}\n"
    )

    lm = cast(LanguageModel, model)
    for i in range(args.num_samples):
        sample_seed = None if args.seed is None else args.seed + i
        cfg = SamplingConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            seed=sample_seed,
        )
        new_ids = generate(lm, prompt_ids, cfg, eos_id=tokenizer.eos_id, device=device)
        continuation = tokenizer.decode(new_ids, skip_special_tokens=True)
        print(f"--- Sample {i + 1} (seed={sample_seed}) ---")
        print(f"{args.prompt}{continuation}\n")


if __name__ == "__main__":
    main()

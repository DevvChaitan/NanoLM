"""Reproducible training loop, exact NLL/perplexity evaluator, and safe checkpointing."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from nanolm.data import get_batch, iter_eval_batches
from nanolm.models import BigramConfig, BigramLM
from nanolm.tokenizer import CharTokenizer
from nanolm.utils import count_parameters, resolve_device, seed_everything


@dataclass(frozen=True)
class TrainConfig:
    """Experiment hyperparameters loaded from YAML (zero hardcoded magic numbers)."""

    run_name: str = "bigram"
    model_type: str = "bigram"
    data_dir: str = "data/processed/tinystories"
    checkpoint_dir: str = "checkpoints"
    device: str = "auto"
    seed: int = 42
    block_size: int = 128
    batch_size: int = 64
    eval_batch_size: int = 128
    max_steps: int = 2000
    eval_interval: int = 250
    lr: float = 1e-2
    weight_decay: float = 0.01
    label_smoothing: float = 0.0
    init_std: float = 0.02

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}.")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalMetrics:
    """Exact cross-entropy evaluation metrics (always computed with label_smoothing=0.0)."""

    loss: float
    perplexity: float
    num_tokens: int


@dataclass(frozen=True)
class TrainResult:
    """Summary metrics returned at the end of a training run."""

    best_val_loss: float
    best_val_perplexity: float
    test_loss: float
    test_perplexity: float
    tokens_per_sec: float
    num_params: int
    checkpoint_path: Path


@torch.inference_mode()
def evaluate_nll(
    model: nn.Module,
    data: Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> EvalMetrics:
    """Compute exact average NLL and perplexity across every target token in `data[1:]`.

    Always uses `label_smoothing=0.0` so every model is graded on the exact same ruler.
    """
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    try:
        for x, y in iter_eval_batches(
            data, block_size=block_size, batch_size=batch_size, device=device
        ):
            logits, _ = model(x)
            nll_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
                label_smoothing=0.0,
            )
            total_nll += float(nll_sum.item())
            total_tokens += int(y.numel())
    finally:
        model.train(was_training)

    avg_loss = total_nll / total_tokens
    return EvalMetrics(loss=avg_loss, perplexity=math.exp(avg_loss), num_tokens=total_tokens)


def build_model(config: TrainConfig, vocab_size: int) -> tuple[nn.Module, dict[str, Any]]:
    """Construct the configured NanoLM architecture and return (model, model_config_dict)."""
    if config.model_type == "bigram":
        model_cfg = BigramConfig(
            vocab_size=vocab_size,
            block_size=config.block_size,
            init_std=config.init_std,
        )
        return BigramLM(model_cfg), model_cfg.to_dict()
    raise ValueError(f"Unsupported model_type: {config.model_type!r}")


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    model_type: str,
    model_config: dict[str, Any],
    tokenizer: CharTokenizer,
    train_config: TrainConfig,
    metrics: dict[str, float],
) -> None:
    """Atomically write a `weights_only=True`-safe checkpoint to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "model_type": model_type,
        "model_config": model_config,
        "tokenizer": tokenizer.to_dict(),
        "train_config": train_config.to_dict(),
        "metrics": metrics,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[nn.Module, CharTokenizer, dict[str, Any]]:
    """Load a saved NanoLM checkpoint safely using `weights_only=True`."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model_type = str(payload["model_type"])
    model_cfg_dict = dict(payload["model_config"])
    tokenizer = CharTokenizer.from_dict(dict(payload["tokenizer"]))

    if model_type == "bigram":
        model: nn.Module = BigramLM(BigramConfig(**model_cfg_dict))
    else:
        raise ValueError(f"Unsupported model_type in checkpoint: {model_type!r}")

    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    return model, tokenizer, payload


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def train_run(
    config: TrainConfig,
    train_ids: Tensor,
    val_ids: Tensor,
    test_ids: Tensor,
    tokenizer: CharTokenizer,
    *,
    verbose: bool = True,
) -> TrainResult:
    """Run full training, periodic exact validation, best checkpointing, and final test eval."""
    seed_everything(config.seed)
    device = resolve_device(config.device)

    model, model_cfg_dict = build_model(config, vocab_size=tokenizer.vocab_size)
    model.to(device)
    num_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    batch_rng = torch.Generator(device="cpu").manual_seed(config.seed)

    checkpoint_path = Path(config.checkpoint_dir) / config.run_name / "best.pt"
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    uniform_nll = math.log(tokenizer.vocab_size)

    if verbose:
        print(
            f"=== NanoLM Train ({config.run_name}) ===\n"
            f"Device: {device} | Model: {config.model_type} | Params: {num_params:,} | "
            f"Vocab: {tokenizer.vocab_size}\n"
            f"Theoretical uniform NLL: {uniform_nll:.4f} (ppl {tokenizer.vocab_size:.1f})\n"
            f"Train tokens: {len(train_ids):,} | Val tokens: {len(val_ids):,} | "
            f"Test tokens: {len(test_ids):,}",
            flush=True,
        )

    # Step 0 sanity-check evaluation before any gradient updates
    init_val = evaluate_nll(model, val_ids, config.block_size, config.eval_batch_size, device)
    if verbose:
        print(
            f"Step    0 | val_loss {init_val.loss:.4f} | val_ppl {init_val.perplexity:.2f}",
            flush=True,
        )

    model.train()
    tokens_per_step = config.batch_size * config.block_size
    train_compute_seconds = 0.0

    for step in range(1, config.max_steps + 1):
        _sync_device(device)
        t0 = perf_counter()

        x, y = get_batch(train_ids, config.block_size, config.batch_size, device, batch_rng)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y, label_smoothing=config.label_smoothing)
        assert loss is not None
        loss.backward()
        optimizer.step()

        _sync_device(device)
        train_compute_seconds += perf_counter() - t0

        train_loss_val = float(loss.item())
        if not math.isfinite(train_loss_val):
            raise RuntimeError(f"Non-finite training loss at step {step}: {train_loss_val}")

        if step % config.eval_interval == 0 or step == config.max_steps:
            val_metrics = evaluate_nll(
                model, val_ids, config.block_size, config.eval_batch_size, device
            )
            marker = ""
            if val_metrics.loss < best_val_loss:
                best_val_loss = val_metrics.loss
                best_val_ppl = val_metrics.perplexity
                save_checkpoint(
                    checkpoint_path,
                    model=model,
                    model_type=config.model_type,
                    model_config=model_cfg_dict,
                    tokenizer=tokenizer,
                    train_config=config,
                    metrics={
                        "step": float(step),
                        "val_loss": best_val_loss,
                        "val_perplexity": best_val_ppl,
                    },
                )
                marker = " [best]"

            if verbose:
                avg_tps = (step * tokens_per_step) / max(train_compute_seconds, 1e-9)
                print(
                    f"Step {step:4d} | train_loss {train_loss_val:.4f} | "
                    f"val_loss {val_metrics.loss:.4f} | val_ppl {val_metrics.perplexity:.2f} | "
                    f"{avg_tps:,.0f} tok/s{marker}",
                    flush=True,
                )

    # Reload best checkpoint and grade once on the untouched held-out test split
    best_model, _, _ = load_checkpoint(checkpoint_path, device)
    test_metrics = evaluate_nll(
        best_model, test_ids, config.block_size, config.eval_batch_size, device
    )
    tokens_per_sec = (config.max_steps * tokens_per_step) / max(train_compute_seconds, 1e-9)

    if verbose:
        print(
            f"\n=== Final Best Checkpoint Evaluation ===\n"
            f"Best Val  -> NLL: {best_val_loss:.4f} | Perplexity: {best_val_ppl:.2f}\n"
            f"Held Test -> NLL: {test_metrics.loss:.4f} | "
            f"Perplexity: {test_metrics.perplexity:.2f} "
            f"({test_metrics.num_tokens:,} targets)\n"
            f"Avg Train Throughput: {tokens_per_sec:,.0f} tokens/sec on {device}\n"
            f"Saved checkpoint: {checkpoint_path}",
            flush=True,
        )

    return TrainResult(
        best_val_loss=best_val_loss,
        best_val_perplexity=best_val_ppl,
        test_loss=test_metrics.loss,
        test_perplexity=test_metrics.perplexity,
        tokens_per_sec=tokens_per_sec,
        num_params=num_params,
        checkpoint_path=checkpoint_path,
    )

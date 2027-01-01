"""Modern autoregressive decoding: Greedy, Temperature, Top-K, Top-P (nucleus), and Min-P."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from nanolm.models.base import LanguageModel


@dataclass(frozen=True)
class SamplingConfig:
    """Controls how raw next-token logits are converted into sampled token IDs."""

    max_new_tokens: int = 200
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    min_p: float = 0.0
    seed: int | None = None
    stop_on_eos: bool = True

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0.")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be >= 1 when set.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0].")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError("min_p must be in [0.0, 1.0].")


def filter_logits_to_probs(logits: Tensor, config: SamplingConfig) -> Tensor:
    """Apply temperature scaling, Top-K, Top-P, and Min-P filtering to 1D next-token logits."""
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits of shape (V,), got {tuple(logits.shape)}.")

    # Compute sampling math in float32 for numerical stability even if model runs in bf16/fp16
    scaled = logits.float()
    if config.temperature == 0.0:
        probs = torch.zeros_like(scaled)
        probs[int(torch.argmax(scaled).item())] = 1.0
        return probs

    scaled = scaled / config.temperature

    # 1. Top-K: keep only the K highest-scoring logits
    if config.top_k is not None and config.top_k < scaled.numel():
        kth_value = torch.topk(scaled, k=config.top_k).values[-1]
        scaled = scaled.masked_fill(scaled < kth_value, float("-inf"))

    probs = F.softmax(scaled, dim=-1)

    # 2. Top-P (Nucleus): keep smallest sorted prefix whose cumulative probability reaches top_p
    if config.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        # Shift cumulative mass right by 1 so the token that crosses top_p is ALWAYS kept
        prev_cum = torch.cat((sorted_probs.new_zeros(1), sorted_probs.cumsum(dim=0)[:-1]))
        keep_sorted = prev_cum < config.top_p
        keep_sorted[0] = True  # always retain at least the single top token
        filtered_sorted = sorted_probs.masked_fill(~keep_sorted, 0.0)
        probs = torch.zeros_like(probs).scatter(0, sorted_idx, filtered_sorted)

    # 3. Min-P: drop tokens weaker than min_p * max_prob (scales cleanly with model confidence)
    if config.min_p > 0.0:
        max_prob = probs.max()
        threshold = config.min_p * max_prob
        probs = probs.masked_fill(probs < threshold, 0.0)

    total = probs.sum()
    if total <= 0.0 or not torch.isfinite(total):
        fallback = torch.zeros_like(probs)
        fallback[int(torch.argmax(logits).item())] = 1.0
        return fallback
    return probs / total


def sample_next_token(
    logits: Tensor,
    config: SamplingConfig,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single next token ID from 1D logits of shape (V,)."""
    if config.temperature == 0.0:
        return int(torch.argmax(logits).item())
    probs = filter_logits_to_probs(logits, config)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())


@torch.inference_mode()
def generate(
    model: LanguageModel,
    prompt_ids: list[int],
    config: SamplingConfig,
    *,
    eos_id: int | None = None,
    device: torch.device | None = None,
) -> list[int]:
    """Autoregressively generate new token IDs given a non-empty prompt."""
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token ID.")

    model_device = device if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()

    generator: torch.Generator | None = None
    if config.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(config.seed)

    context = torch.tensor([prompt_ids], dtype=torch.long, device=model_device)
    generated: list[int] = []

    try:
        for _ in range(config.max_new_tokens):
            cropped = context[:, -model.block_size :]
            logits, _ = model(cropped)
            next_logits = logits[0, -1].detach().cpu()
            next_id = sample_next_token(next_logits, config, generator=generator)
            generated.append(next_id)
            if config.stop_on_eos and eos_id is not None and next_id == eos_id:
                break
            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=model_device)
            context = torch.cat((context, next_tensor), dim=1)
    finally:
        model.train(was_training)

    return generated

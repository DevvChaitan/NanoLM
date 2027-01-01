"""Token dataset loading, random training batching, and exact sequential evaluation batching."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from nanolm.tokenizer import Tokenizer


@dataclass(frozen=True)
class EncodedSplits:
    """Encoded 1D token ID tensors for train, validation, and test splits."""

    train: Tensor
    val: Tensor
    test: Tensor


def load_encoded_splits(data_dir: Path, tokenizer: Tokenizer) -> EncodedSplits:
    """Read train.txt, val.txt, and test.txt and encode each into a 1D int64 tensor."""
    splits: dict[str, Tensor] = {}
    for name in ("train", "val", "test"):
        path = data_dir / f"{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing split file {path}. Run `python scripts/prepare_data.py` first."
            )
        text = path.read_text(encoding="utf-8")
        ids = tokenizer.encode(text)
        if len(ids) < 2:
            raise ValueError(f"Split {name} has fewer than 2 tokens.")
        splits[name] = torch.tensor(ids, dtype=torch.long)
    return EncodedSplits(train=splits["train"], val=splits["val"], test=splits["test"])


def get_batch(
    data: Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample a random batch of (x, y) shifted token windows of shape (B, T)."""
    max_start = len(data) - block_size
    if max_start <= 0:
        raise ValueError(f"Data length ({len(data)}) must exceed block_size ({block_size}).")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(block_size, dtype=torch.long)
    idx = starts[:, None] + offsets[None, :]
    x = data[idx].to(device, non_blocking=device.type == "cuda")
    y = data[idx + 1].to(device, non_blocking=device.type == "cuda")
    return x, y


def iter_eval_batches(
    data: Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield every target token in `data[1:]` exactly once in sequential non-overlapping chunks."""
    total_targets = len(data) - 1
    if total_targets <= 0:
        raise ValueError("Evaluation data must contain at least 2 tokens.")

    full_windows, tail = divmod(total_targets, block_size)
    offsets = torch.arange(block_size, dtype=torch.long)

    for start_win in range(0, full_windows, batch_size):
        end_win = min(start_win + batch_size, full_windows)
        starts = torch.arange(start_win, end_win, dtype=torch.long) * block_size
        idx = starts[:, None] + offsets[None, :]
        yield data[idx].to(device), data[idx + 1].to(device)

    if tail > 0:
        tail_start = full_windows * block_size
        x_tail = data[tail_start : tail_start + tail].unsqueeze(0).to(device)
        y_tail = data[tail_start + 1 : tail_start + tail + 1].unsqueeze(0).to(device)
        yield x_tail, y_tail

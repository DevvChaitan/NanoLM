"""Device selection, reproducibility seeding, and model utility helpers."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', 'mps', or 'cpu' without platform lock-in."""
    name = requested.lower().strip()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported device '{requested}'. Expected auto, cuda, mps, or cpu.")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Requested device 'mps', but MPS is not available.")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """Return total unique parameter count in a model."""
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)

"""Shared protocol for all NanoLM language models (Bigram, MLP, WaveNet, Transformer)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from torch import Tensor, nn


class LanguageModel(Protocol):
    """Unified interface so every NanoLM model plugs into the same trainer, eval, and sampler."""

    vocab_size: int
    block_size: int
    training: bool

    def __call__(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        *,
        label_smoothing: float = 0.0,
    ) -> tuple[Tensor, Tensor | None]: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...

    def eval(self) -> LanguageModel: ...

    def train(self, mode: bool = True) -> LanguageModel: ...

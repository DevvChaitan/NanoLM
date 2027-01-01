"""Neural Bigram language model baseline (`nn.Embedding(V, V)` + fused `F.cross_entropy`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BigramConfig:
    """Configuration for the BigramLM baseline."""

    vocab_size: int
    block_size: int = 128
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2.")
        if self.block_size < 1:
            raise ValueError("block_size must be >= 1.")
        if self.init_std < 0.0:
            raise ValueError("init_std must be >= 0.0.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BigramLM(nn.Module):
    """Predicts next-token logits solely from the current token via a learned (V, V) lookup table.

    Mathematically identical to `one_hot(idx) @ W` with `F.cross_entropy`, but avoids allocating
    sparse (B, T, V) one-hot matrices and uses PyTorch's numerically stable log-sum-exp kernel.
    """

    def __init__(self, config: BigramConfig) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        # Small std near 0 puts initial logits near 0 -> initial loss starts near uniform ln(V)
        nn.init.normal_(self.token_embedding_table.weight, mean=0.0, std=self.config.init_std)

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        *,
        label_smoothing: float = 0.0,
    ) -> tuple[Tensor, Tensor | None]:
        """Map token IDs of shape (B, T) to logits (B, T, V) and optional cross-entropy loss."""
        logits: Tensor = self.token_embedding_table(idx)
        loss: Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                label_smoothing=label_smoothing,
            )
        return logits, loss

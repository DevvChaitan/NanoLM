"""Unit and mathematical convergence tests for BigramLM."""

from __future__ import annotations

import math

import torch

from nanolm.models import BigramConfig, BigramLM


def test_bigram_shapes_param_count_initial_loss_and_gradients() -> None:
    torch.manual_seed(42)
    vocab_size = 73
    model = BigramLM(BigramConfig(vocab_size=vocab_size, block_size=16, init_std=0.02))

    assert sum(p.numel() for p in model.parameters()) == vocab_size * vocab_size

    x = torch.randint(0, vocab_size, (4, 16))
    y = torch.randint(0, vocab_size, (4, 16))
    logits, loss = model(x, y)

    assert logits.shape == (4, 16, vocab_size)
    assert loss is not None and loss.ndim == 0

    # Near-zero init should start very close to theoretical uniform NLL = ln(V)
    expected_uniform_nll = math.log(vocab_size)
    assert abs(loss.item() - expected_uniform_nll) < 0.08

    loss.backward()
    grad = model.token_embedding_table.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0


def test_neural_bigram_converges_to_analytical_counting_nll() -> None:
    """Prove gradient descent on BigramLM matches the exact closed-form counting Bigram NLL."""
    torch.manual_seed(0)
    text = (
        "the cat sat on the mat. the dog sat on the log. "
        "the cat chased the dog and the dog chased the cat. "
    ) * 10
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    vocab_size = len(chars)
    ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    x = ids[:-1]
    y = ids[1:]

    # 1. Exact closed-form analytical counting Bigram NLL (zero smoothing)
    counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
    for i, j in zip(x.tolist(), y.tolist(), strict=True):
        counts[i, j] += 1.0
    probs = counts / counts.sum(dim=1, keepdim=True)
    exact_nll = float(-probs[x, y].log().mean().item())

    # 2. Train neural BigramLM on the exact same pairs with zero weight decay
    model = BigramLM(BigramConfig(vocab_size=vocab_size, block_size=len(x), init_std=0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.2)

    x_batch = x.unsqueeze(0)
    y_batch = y.unsqueeze(0)
    final_loss = float("inf")
    for _ in range(400):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x_batch, y_batch)
        assert loss is not None
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    assert abs(final_loss - exact_nll) < 1e-3, (
        f"Neural Bigram ({final_loss:.6f}) did not converge to exact count NLL ({exact_nll:.6f})"
    )

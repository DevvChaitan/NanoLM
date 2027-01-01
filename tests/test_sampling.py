"""Unit tests for Greedy, Temperature, Top-K, Top-P, Min-P, and seeded generation."""

from __future__ import annotations

import torch

from nanolm.models import BigramConfig, BigramLM
from nanolm.sampling import SamplingConfig, filter_logits_to_probs, generate, sample_next_token


def test_greedy_and_top_k_1_select_argmax() -> None:
    logits = torch.tensor([0.5, 2.3, -1.0, 1.1])
    greedy_id = sample_next_token(logits, SamplingConfig(temperature=0.0))
    topk1_id = sample_next_token(logits, SamplingConfig(temperature=1.0, top_k=1))
    assert greedy_id == 1
    assert topk1_id == 1


def test_top_p_filters_tail_tokens() -> None:
    # Softmax([2.0, 1.5, 0.0, -2.0]) ≈ [0.57, 0.35, 0.08, 0.01]; top 2 sum to 0.92 > 0.90
    logits = torch.tensor([2.0, 1.5, 0.0, -2.0])
    probs = filter_logits_to_probs(logits, SamplingConfig(temperature=1.0, top_p=0.90))
    assert probs[0].item() > 0.0
    assert probs[1].item() > 0.0
    assert probs[2].item() == 0.0
    assert probs[3].item() == 0.0
    assert abs(probs.sum().item() - 1.0) < 1e-6


def test_min_p_filters_relative_to_top_probability() -> None:
    # Softmax([2.0, 1.5, 0.0, -2.0]) ≈ [0.57, 0.35, 0.08, 0.01]
    # min_p=0.10 -> threshold = 0.057 -> keeps tokens 0, 1, 2 and drops token 3 (0.01)
    logits = torch.tensor([2.0, 1.5, 0.0, -2.0])
    probs = filter_logits_to_probs(logits, SamplingConfig(temperature=1.0, min_p=0.10))
    assert probs[0].item() > 0.0
    assert probs[1].item() > 0.0
    assert probs[2].item() > 0.0
    assert probs[3].item() == 0.0
    assert abs(probs.sum().item() - 1.0) < 1e-6


def test_generate_seed_reproducibility_and_stop_on_eos() -> None:
    torch.manual_seed(7)
    model = BigramLM(BigramConfig(vocab_size=12, block_size=8))

    cfg = SamplingConfig(
        max_new_tokens=20, temperature=0.9, min_p=0.05, seed=123, stop_on_eos=False
    )
    run_a = generate(model, [1, 2, 3], cfg, eos_id=0)
    run_b = generate(model, [1, 2, 3], cfg, eos_id=0)
    assert run_a == run_b
    assert len(run_a) == 20

    # Force EOS (token 0) to be overwhelmingly likely from any input token
    with torch.no_grad():
        model.token_embedding_table.weight.fill_(-10.0)
        model.token_embedding_table.weight[:, 0] = 10.0

    stopped = generate(
        model,
        [1],
        SamplingConfig(max_new_tokens=20, temperature=0.0, stop_on_eos=True),
        eos_id=0,
    )
    assert stopped == [0]

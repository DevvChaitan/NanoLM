"""End-to-end smoke test for training, exact evaluation, and checkpoint reload parity."""

from __future__ import annotations

from pathlib import Path

import torch

from nanolm.models import BigramConfig, BigramLM
from nanolm.tokenizer import DEFAULT_EOS_TOKEN, CharTokenizer
from nanolm.train import TrainConfig, evaluate_nll, load_checkpoint, train_run


def test_evaluate_nll_counts_every_target_including_tail() -> None:
    torch.manual_seed(0)
    model = BigramLM(BigramConfig(vocab_size=10, block_size=4))
    # 11 tokens -> 10 targets -> 2 full windows of 4 + 1 tail of 2
    data = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0], dtype=torch.long)
    metrics = evaluate_nll(model, data, block_size=4, batch_size=2, device=torch.device("cpu"))
    assert metrics.num_tokens == 10

    # Compare against direct single-pass exact cross-entropy on all 10 targets
    logits, loss = model(data[:-1].unsqueeze(0), data[1:].unsqueeze(0))
    assert logits.shape == (1, 10, 10)
    assert loss is not None
    assert abs(metrics.loss - loss.item()) < 1e-6


def test_smoke_train_decreases_loss_and_checkpoint_reloads_identically(tmp_path: Path) -> None:
    story = f"Once upon a time, a tiny fox ran fast.\n{DEFAULT_EOS_TOKEN}\n"
    train_text = story * 40
    val_text = story * 10
    test_text = story * 10

    tok = CharTokenizer.from_text(train_text)
    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
    test_ids = torch.tensor(tok.encode(test_text), dtype=torch.long)

    cfg = TrainConfig(
        run_name="smoke-bigram",
        model_type="bigram",
        checkpoint_dir=str(tmp_path / "checkpoints"),
        device="cpu",
        seed=42,
        block_size=32,
        batch_size=16,
        eval_batch_size=16,
        max_steps=80,
        eval_interval=40,
        lr=0.05,
        weight_decay=0.0,
    )

    result = train_run(cfg, train_ids, val_ids, test_ids, tok, verbose=False)
    assert result.checkpoint_path.is_file()
    assert result.best_val_loss < 1.5
    assert result.test_loss < 1.5

    reloaded_model, reloaded_tok, payload = load_checkpoint(
        result.checkpoint_path, torch.device("cpu")
    )
    assert reloaded_tok.vocab_size == tok.vocab_size
    assert payload["model_type"] == "bigram"

    reloaded_eval = evaluate_nll(
        reloaded_model, test_ids, cfg.block_size, cfg.eval_batch_size, torch.device("cpu")
    )
    assert abs(reloaded_eval.loss - result.test_loss) < 1e-6

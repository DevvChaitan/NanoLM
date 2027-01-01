"""Unit tests for CharTokenizer round-trip fidelity, atomic EOS, and serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from nanolm.tokenizer import DEFAULT_EOS_TOKEN, CharTokenizer


def test_char_tokenizer_round_trip_and_atomic_eos() -> None:
    corpus = f"Hello world!\n{DEFAULT_EOS_TOKEN}\nOnce upon a time.\n{DEFAULT_EOS_TOKEN}\n"
    tok = CharTokenizer.from_text(corpus)

    assert tok.eos_id == 0
    assert tok.encode(DEFAULT_EOS_TOKEN) == [0]

    ids = tok.encode(corpus)
    assert ids.count(tok.eos_id) == 2
    assert tok.decode(ids) == corpus
    assert DEFAULT_EOS_TOKEN not in tok.decode(ids, skip_special_tokens=True)


def test_char_tokenizer_unknown_char_raises() -> None:
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="not in tokenizer vocabulary"):
        tok.encode("abz")


def test_char_tokenizer_save_and_load(tmp_path: Path) -> None:
    tok = CharTokenizer.from_text("The quick brown fox.\n")
    path = tmp_path / "tokenizer.json"
    tok.save(path)

    loaded = CharTokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.eos_id == tok.eos_id
    sample = f"The fox.{DEFAULT_EOS_TOKEN}"
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample

"""Pluggable tokenizer protocol and character-level tokenizer with atomic EOS support."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

DEFAULT_EOS_TOKEN = "<|endoftext|>"


class Tokenizer(Protocol):
    """Minimal contract shared by character-level and future BPE tokenizers."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str: ...

    def to_dict(self) -> dict[str, Any]: ...


class CharTokenizer:
    """Character-level tokenizer that encodes `<|endoftext|>` as a single special token (ID 0)."""

    def __init__(self, chars: list[str], eos_token: str = DEFAULT_EOS_TOKEN) -> None:
        if not chars:
            raise ValueError("Character list must not be empty.")
        if len(set(chars)) != len(chars):
            raise ValueError("Character list must not contain duplicates.")
        self.eos_token = eos_token
        self._itos: list[str] = [eos_token, *chars]
        self._stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self._itos)}

    @classmethod
    def from_text(cls, text: str, eos_token: str = DEFAULT_EOS_TOKEN) -> CharTokenizer:
        """Fit character vocabulary strictly from training text (excluding the EOS delimiter)."""
        stripped = text.replace(eos_token, "")
        chars = sorted(set(stripped))
        return cls(chars=chars, eos_token=eos_token)

    @property
    def vocab_size(self) -> int:
        return len(self._itos)

    @property
    def eos_id(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        """Encode string to integer IDs, treating eos_token atomically as ID 0."""
        ids: list[int] = []
        segments = text.split(self.eos_token)
        for seg_idx, segment in enumerate(segments):
            for ch in segment:
                tok_id = self._stoi.get(ch)
                if tok_id is None:
                    raise ValueError(f"Character {ch!r} is not in tokenizer vocabulary.")
                ids.append(tok_id)
            if seg_idx < len(segments) - 1:
                ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        """Decode integer token IDs back into a string."""
        pieces: list[str] = []
        for tok_id in ids:
            if tok_id < 0 or tok_id >= self.vocab_size:
                raise ValueError(f"Token ID {tok_id} out of range [0, {self.vocab_size}).")
            if skip_special_tokens and tok_id == self.eos_id:
                continue
            pieces.append(self._itos[tok_id])
        return "".join(pieces)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "char",
            "eos_token": self.eos_token,
            "chars": self._itos[1:],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CharTokenizer:
        if payload.get("type") != "char":
            raise ValueError(f"Unsupported tokenizer type: {payload.get('type')!r}")
        return cls(chars=list(payload["chars"]), eos_token=str(payload["eos_token"]))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

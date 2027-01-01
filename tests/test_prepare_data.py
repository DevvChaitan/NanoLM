"""Unit tests for TinyStories data cleaning, filtering, and leakage-free splitting."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _load_prepare_data_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("prepare_data", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_normalize_story_fixes_unicode_mojibake_and_artifacts() -> None:
    prep = _load_prepare_data_module()
    raw = (
        "-\n“Hello,” said René—it\x92s a café…\n=======================\n\n\nIt`s \x93great\x94!   "
    )
    cleaned = prep.normalize_story(raw)
    assert cleaned == '"Hello," said Rene-it\'s a cafe...\n\nIt\'s "great"!'
    assert cleaned.isascii()


def test_prepare_dataset_filters_truncations_deduplicates_and_prevents_leakage(
    tmp_path: Path,
) -> None:
    prep = _load_prepare_data_module()

    valid_stories = [
        f"Once upon a time, story number {i} had a curious little fox who found a bright red ball "
        f"in the sunny meadow and played all day until sunset."
        for i in range(20)
    ]
    raw_stories = [
        "u don't start mid word even if this story is definitely longer than one hundred "
        "characters and ends with a proper period at the end.",
        "Once upon a time a story got cut off right in the middle of a sentence even though it "
        "was well over one hundred characters long so it ends on the",
        valid_stories[0],  # exact duplicate of story 0
        *valid_stories,
    ]
    raw_path = tmp_path / "raw.txt"
    raw_path.write_text(f"\n{prep.EOS_TOKEN}\n".join(raw_stories), encoding="utf-8")

    out_dir = tmp_path / "processed"
    report = prep.prepare_dataset(
        raw_path=raw_path,
        out_dir=out_dir,
        max_chars=0,
        seed=42,
        min_story_chars=50,
    )

    assert report.dropped_bad_start == 1
    assert report.dropped_bad_end == 1
    assert report.dropped_duplicates == 1
    assert report.cleaned_stories_total == 20
    assert report.train_stories == 16
    assert report.val_stories == 2
    assert report.test_stories == 2

    train_docs = set((out_dir / "train.txt").read_text(encoding="utf-8").split(prep.EOS_TOKEN))
    val_docs = set((out_dir / "val.txt").read_text(encoding="utf-8").split(prep.EOS_TOKEN))
    test_docs = set((out_dir / "test.txt").read_text(encoding="utf-8").split(prep.EOS_TOKEN))
    train_docs.discard("\n")
    val_docs.discard("\n")
    test_docs.discard("\n")
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)


def test_is_valid_start_and_end_helpers() -> None:
    prep = _load_prepare_data_module()
    assert prep.is_valid_start("Once upon a time.")
    assert prep.is_valid_start('"Hello," she said.')
    assert not prep.is_valid_start("u don't start like this.")
    assert prep.is_valid_end("They lived happily ever after.")
    assert prep.is_valid_end("And then...\nThe End")
    assert not prep.is_valid_end("The bear opened its mouth and ate the")


@pytest.mark.parametrize("bad_char", ["\x92", "\x93", "\x94", "“", "”", "’", "—", "…"])
def test_known_non_ascii_chars_are_eliminated(bad_char: str) -> None:
    prep = _load_prepare_data_module()
    out = prep.normalize_story(f"Word{bad_char}end.")
    assert out.isascii()

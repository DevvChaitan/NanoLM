"""Download, clean, and deterministically split TinyStories into train/val/test sets.

Usage:
    python scripts/prepare_data.py --max-chars 5000000 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt"
)
EOS_TOKEN = "<|endoftext|>"

# Explicit replacements for fancy typography and broken Windows-1252 control bytes (mojibake)
CHAR_REPLACEMENTS: dict[str, str] = {
    "\u201c": '"',  # left double curly quote
    "\u201d": '"',  # right double curly quote
    "\u2018": "'",  # left single curly quote
    "\u2019": "'",  # right single curly quote
    "\u2013": "-",  # en-dash
    "\u2014": "-",  # em-dash
    "\u2026": "...",  # horizontal ellipsis
    "\x92": "'",  # CP1252 right single quote mojibake
    "\x93": '"',  # CP1252 left double quote mojibake
    "\x94": '"',  # CP1252 right double quote mojibake
    "`": "'",  # stray backtick used as apostrophe (e.g. it`s)
}

DIVIDER_LINE_RE = re.compile(r"^\s*={3,}\s*$", flags=re.MULTILINE)
LEADING_JUNK_RE = re.compile(r"^[-\s]+")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class CleaningReport:
    raw_bytes: int
    raw_stories: int
    dropped_empty: int
    dropped_bad_start: int
    dropped_bad_end: int
    dropped_too_short: int
    dropped_duplicates: int
    cleaned_stories_total: int
    selected_stories: int
    train_stories: int
    val_stories: int
    test_stories: int
    train_chars: int
    val_chars: int
    test_chars: int
    dropped_unseen_char_stories: int
    vocab_size_excluding_eos: int
    vocab_chars: str
    seed: int
    max_chars: int
    train_sha256: str
    val_sha256: str
    test_sha256: str


def download_if_missing(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached raw dataset: {dest} ({dest.stat().st_size / (1024**2):.2f} MB)")
        return
    print(f"Downloading {url} -> {dest} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"Downloaded: {dest} ({dest.stat().st_size / (1024**2):.2f} MB)")


def normalize_story(text: str) -> str:
    """Normalize typography, fix mojibake, fold accents to pure ASCII, and tidy whitespace."""
    for src, dst in CHAR_REPLACEMENTS.items():
        text = text.replace(src, dst)

    # Fold accented Latin letters (e.g., é -> e, ñ -> n) and drop any remaining non-ASCII
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

    # Normalize line endings and remove stray artifact lines like "======================="
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = DIVIDER_LINE_RE.sub("", text)

    # Strip trailing whitespace on each line and collapse excessive spaces/newlines
    lines = [MULTI_SPACE_RE.sub(" ", line.strip()) for line in text.split("\n")]
    text = "\n".join(lines).strip()
    text = MULTI_NEWLINE_RE.sub("\n\n", text)

    # Fix rare leading stray dash/whitespace artifacts (e.g., "-\nOnce upon a time...")
    if text.startswith("-\n"):
        text = LEADING_JUNK_RE.sub("", text)

    return text.strip()


def is_valid_start(story: str) -> bool:
    return bool(story) and (story[0].isupper() or story[0] in "\"'" or story[0].isdigit())


def is_valid_end(story: str) -> bool:
    return bool(story) and (story[-1] in ".!?\"'" or story.endswith("The End"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_split(path: Path, stories: list[str]) -> int:
    content = f"\n{EOS_TOKEN}\n".join(stories) + f"\n{EOS_TOKEN}\n"
    path.write_text(content, encoding="utf-8", newline="\n")
    return len(content)


def prepare_dataset(
    raw_path: Path,
    out_dir: Path,
    max_chars: int,
    seed: int,
    min_story_chars: int = 100,
) -> CleaningReport:
    raw_bytes = raw_path.stat().st_size
    raw_text = raw_path.read_text(encoding="utf-8")
    raw_segments = raw_text.split(EOS_TOKEN)

    dropped_empty = 0
    dropped_bad_start = 0
    dropped_bad_end = 0
    dropped_too_short = 0
    dropped_duplicates = 0

    seen: set[str] = set()
    cleaned: list[str] = []

    for seg in raw_segments:
        story = normalize_story(seg)
        if not story:
            dropped_empty += 1
            continue
        if len(story) < min_story_chars:
            dropped_too_short += 1
            continue
        if not is_valid_start(story):
            dropped_bad_start += 1
            continue
        if not is_valid_end(story):
            dropped_bad_end += 1
            continue
        if story in seen:
            dropped_duplicates += 1
            continue
        seen.add(story)
        cleaned.append(story)

    # Deterministic shuffle before subsampling & splitting
    rng = random.Random(seed)
    rng.shuffle(cleaned)

    if max_chars > 0:
        selected: list[str] = []
        total = 0
        for story in cleaned:
            selected.append(story)
            total += len(story) + len(EOS_TOKEN) + 2
            if total >= max_chars:
                break
    else:
        selected = cleaned

    n = len(selected)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)

    train_stories = selected[:n_train]
    val_stories = selected[n_train : n_train + n_val]
    test_stories = selected[n_train + n_val :]

    # Ensure every character appearing in val/test also appears in train
    # so a char-level tokenizer fitted strictly on train.txt never hits an unseen char.
    train_chars_set = set("".join(train_stories)) | {"\n"}
    val_filtered = [s for s in val_stories if set(s).issubset(train_chars_set)]
    test_filtered = [s for s in test_stories if set(s).issubset(train_chars_set)]
    dropped_unseen = (len(val_stories) - len(val_filtered)) + (
        len(test_stories) - len(test_filtered)
    )
    val_stories = val_filtered
    test_stories = test_filtered

    # Zero-leakage sanity checks
    train_set, val_set, test_set = set(train_stories), set(val_stories), set(test_stories)
    assert train_set.isdisjoint(val_set), "Data leakage detected between train and val!"
    assert train_set.isdisjoint(test_set), "Data leakage detected between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage detected between val and test!"

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.txt"
    val_path = out_dir / "val.txt"
    test_path = out_dir / "test.txt"

    train_chars = write_split(train_path, train_stories)
    val_chars = write_split(val_path, val_stories)
    test_chars = write_split(test_path, test_stories)

    vocab_chars = "".join(sorted(train_chars_set))

    report = CleaningReport(
        raw_bytes=raw_bytes,
        raw_stories=len(raw_segments),
        dropped_empty=dropped_empty,
        dropped_bad_start=dropped_bad_start,
        dropped_bad_end=dropped_bad_end,
        dropped_too_short=dropped_too_short,
        dropped_duplicates=dropped_duplicates,
        cleaned_stories_total=len(cleaned),
        selected_stories=len(train_stories) + len(val_stories) + len(test_stories),
        train_stories=len(train_stories),
        val_stories=len(val_stories),
        test_stories=len(test_stories),
        train_chars=train_chars,
        val_chars=val_chars,
        test_chars=test_chars,
        dropped_unseen_char_stories=dropped_unseen,
        vocab_size_excluding_eos=len(vocab_chars),
        vocab_chars=vocab_chars,
        seed=seed,
        max_chars=max_chars,
        train_sha256=sha256_file(train_path),
        val_sha256=sha256_file(val_path),
        test_sha256=sha256_file(test_path),
    )

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and clean TinyStories for NanoLM.")
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=Path("data/raw/TinyStoriesV2-GPT4-valid.txt"),
        help="Path to raw TinyStories text file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/tinystories"),
        help="Directory for cleaned train/val/test splits.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=5_000_000,
        help="Target character budget across all splits (0 = use full file).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_if_missing(TINYSTORIES_URL, args.raw_path)
    report = prepare_dataset(
        raw_path=args.raw_path,
        out_dir=args.out_dir,
        max_chars=args.max_chars,
        seed=args.seed,
    )
    print("\n=== TinyStories Cleaning & Split Report ===")
    print(f"Raw segments:         {report.raw_stories:,}")
    print(f"  Dropped empty:      {report.dropped_empty:,}")
    print(f"  Dropped too short:  {report.dropped_too_short:,}")
    print(f"  Dropped bad start:  {report.dropped_bad_start:,}")
    print(f"  Dropped bad end:    {report.dropped_bad_end:,}")
    print(f"  Dropped duplicates: {report.dropped_duplicates:,}")
    print(f"Clean pool total:     {report.cleaned_stories_total:,} stories")
    print(
        f"Selected slice:       {report.selected_stories:,} stories "
        f"(dropped {report.dropped_unseen_char_stories} val/test stories w/ unseen chars)"
    )
    print(f"  train.txt: {report.train_stories:,} stories | {report.train_chars:,} chars")
    print(f"  val.txt:   {report.val_stories:,} stories | {report.val_chars:,} chars")
    print(f"  test.txt:  {report.test_stories:,} stories | {report.test_chars:,} chars")
    print(
        f"Vocab (excl. EOS):    {report.vocab_size_excluding_eos} chars -> {report.vocab_chars!r}"
    )
    print(f"Saved metadata to:    {args.out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()

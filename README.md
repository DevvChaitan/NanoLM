# NanoLM

[![CI](https://github.com/DevvChaitan/NanoLM/actions/workflows/ci.yml/badge.svg)](https://github.com/DevvChaitan/NanoLM/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

From-scratch language modeling in PyTorch to benchmark architectures, training dynamics, and decoding methods on a standardized English stories dataset (TinyStories). Every model uses the same preprocessing pipeline, evaluation harness, and reproducible YAML configs so numbers stay directly comparable.

## Benchmarks

Models are evaluated across every target token in the validation and test splits using exact cross-entropy (`label_smoothing=0.0`). Throughput is measured on an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM).

| Model | Config | Params | Val NLL ↓ | Test NLL ↓ | Test PPL ↓ | Throughput (RTX 4050) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Uniform random *(theoretical)* | — | 0 | 4.2905 | 4.2905 | 73.00 | — |
| **`bigram`** *(neural baseline)* | [`configs/bigram.yaml`](configs/bigram.yaml) | 5,329 | **2.2849** | **2.2848** | **9.82** | 5.98M tok/s |

## Dataset & Preprocessing

Raw text is pulled from `TinyStoriesV2-GPT4-valid.txt` (`21.46 MB`, 27,630 raw stories) via [`scripts/prepare_data.py`](scripts/prepare_data.py):

- **Cleaning:** Normalizes curly quotes, dashes, accents, and broken Windows-1252 bytes (`\x92`–`\x94`) to plain ASCII; removes stray `===` dividers and 82 truncated/incomplete stories; deduplicates normalized stories.
- **Splitting:** Takes a deterministic ~5 MB slice (6,160 whole stories, `seed=42`) and splits 80/10/10 at story boundaries with verified zero overlap across splits.
- **Tokenization:** 73-token character vocabulary (72 ASCII characters + atomic `<|endoftext|>`), yielding 3.95M train, 496k validation, and 485k test tokens.

## Implementation Notes

- **Package (`src/nanolm/`):** Installable `src/` package with automatic `cuda / mps / cpu` selection, pluggable `Tokenizer` protocol (character-level now, swappable to BPE later), shared `LanguageModel` interface, YAML experiment configs, and atomic `weights_only=True` checkpoints.
- **Decoding (`src/nanolm/sampling.py`):** Greedy (`temperature=0`), Temperature scaling, Top-K, Top-P (nucleus), Min-P, and explicit RNG seeds for reproducible generation.
- **Tests & CI:** GitHub Actions runs `ruff check`, `ruff format --check`, `mypy`, and `pytest` on every push (including data cleaning, tokenizer round-trip, decoding filters, smoke training, and a convergence test verifying neural `BigramLM` matches the analytical counting Bigram NLL within `1e-3`).

## Quickstart

### 1. Environment Setup (Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# Windows + NVIDIA CUDA 13.2 (omit --index-url for CPU/MPS)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install --no-build-isolation -e ".[dev]"
```

### 2. Prepare Cleaned Dataset
```powershell
python scripts/prepare_data.py --max-chars 5000000 --seed 42
```

### 3. Train & Sample
```powershell
# Train the Bigram baseline (auto-detects CUDA / MPS / CPU)
python scripts/train.py --config configs/bigram.yaml

# Sample text with Temperature + Min-P decoding
python scripts/sample.py --checkpoint checkpoints/bigram/best.pt --prompt "Once upon a time" --temperature 0.8 --min-p 0.05 --seed 42
```

### 4. Run Quality & Test Suite
```powershell
ruff check .
ruff format --check .
mypy src scripts tests
pytest
```

## Licensing & Credits

- **Code:** Licensed under the [MIT License](LICENSE).
- **Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li is downloaded locally at prep time and licensed separately under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
- **Reference:** Conceptual progression inspired by Andrej Karpathy's [`makemore`](https://github.com/karpathy/makemore) series. All architecture, preprocessing, evaluation, decoding, and tests are implemented independently from scratch.

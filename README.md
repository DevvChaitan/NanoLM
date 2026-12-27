# NanoLM

A clean, from-scratch language modeling repository in PyTorch — progressing systematically from statistical character-level models to modern neural language modeling architectures, with reproducible experiments, unit tests, and modern ML engineering practices.

## Roadmap

| Stage | Focus | Status |
| :--- | :--- | :--- |
| **Part 1** | Bigram Language Model (counting vs. neural, NLL loss, sampling) | Planned |
| **Part 2** | MLP Language Model & Learned Token Embeddings | Planned |
| **Part 3** | Activations, Gradients, Initialization & Normalization Diagnostics | Planned |
| **Part 4** | Manual Backpropagation & Numerical Stability | Planned |
| **Part 5** | Hierarchical Architectures (`WaveNet`-style) & Modern LM Components | Planned |

## Local Environment Setup

Tested on **Python 3.12.6** with an **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** and **CUDA 13.2** (CPU fallback supported).

```powershell
# 1. Create and activate an isolated virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CUDA-enabled PyTorch (Windows / CUDA 13.2)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132

# 3. Install core & development dependencies
python -m pip install numpy matplotlib tqdm pyyaml einops ipykernel ruff mypy pytest
```

## Inspiration & Credits

The learning progression and foundational intuition of `NanoLM` are inspired by Andrej Karpathy's [`makemore`](https://github.com/karpathy/makemore) series. All architecture decisions, implementations, diagnostics, and tests in this repository are written independently from scratch.

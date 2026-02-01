# vLLM Notes

A repository for learning how an inference engine works by building a tiny one.

## Progress

- **Tiny inference engine** (`tiny-inference/`): minimal inference with model loading, autoregressive generation, and **KV cache**. Structure: `model.py` (config + load), `engine.py` (generation with cache), `kv_cache.py`, `cli.py`, `benchmark.py`. Uses MPS (M1/M2 GPU) when available.
- **Benchmarking:** No-cache vs with-cache on same prompt; ~64× speedup with cache on M1 GPU (e.g. ~8 tok/s vs ~0.12 tok/s for 10 tokens).
- **Refactor:** Engine-style layout (model / engine / CLI) so we can add scheduler, paged cache, and batching later.

## Notes

- [Tiny Inference Engine](tiny-inference.md) — What we built, how we benchmark, and what we learned about building an inference engine.

## Quick Start

```bash
# Create venv and install deps
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Download model (once)
.venv/bin/python tiny-inference/download_model.py

# Generate
.venv/bin/python tiny-inference/main.py --prompt "The capital of France is" --max-new-tokens 20

# Benchmark
.venv/bin/python tiny-inference/benchmark.py
```

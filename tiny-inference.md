# Tiny Inference Engine

A minimal inference engine built step-by-step to learn how systems like vLLM work. This doc summarizes what we built, how we benchmark it, and what we learned.

## What We Built

### Structure (aligned with real engines)

- **model.py** — Which model to use and how to load it (config + `load_model_and_tokenizer()`).
- **engine.py** — The inference engine: generation loop with optional KV cache (`generate()`, `get_device()`). Uses the model; owns the cache.
- **kv_cache.py** — KV cache: holds `past_key_values` so we pass only the new token each decode step.
- **cli.py** — Entry point: parses args (prompt, max_new_tokens, --no-cache), loads model, calls engine, prints output.
- **main.py** — Thin wrapper that delegates to the CLI.
- **benchmark.py** — Times no-cache vs with-cache using the engine; reports tokens/sec and speedup.

Flow: **CLI** → loads model via **model.py** → calls **engine.generate()** (with **KVCache** inside) → prints result.

### Features

1. **Load model** — From local `model/` (TinyLlama) or Hugging Face Hub.
2. **Single forward** — Prompt → logits → next token (greedy).
3. **Autoregressive loop** — Without cache: full sequence each step (correct but slow). With cache: prefill once, then one token + `past_key_values` per step (fast).
4. **KV cache** — Model accepts `past_key_values`; we store and pass it back so the model doesn’t re-run on previous tokens. The model natively understands the cache.
5. **Device** — MPS (M1/M2 GPU) if available, else CPU.
6. **Benchmark** — Same prompt and `max_new_tokens` for no-cache and with-cache; compare time and tokens/sec.

## Benchmarking

- **What we measure:** Total time and tokens per second for generating N new tokens, with and without KV cache.
- **How:** `benchmark.py` loads the model once, then:
  1. Runs `engine.generate(..., use_cache=False)` and times it.
  2. Runs `engine.generate(..., use_cache=True)` and times it.
  3. Compares outputs (same token ids) and prints speedup.

**Example (M1, 10 tokens):** With cache ~64× faster than no-cache (e.g. ~8 tok/s vs ~0.12 tok/s). On CPU the cache can be slightly slower due to overhead; on GPU it’s a large win.

## What We Learned About Building an Inference Engine

1. **First problem to solve:** The autoregressive loop without cache re-runs the full sequence every step (work ∝ n²). The first improvement is the **KV cache**: prefill once, then pass only the new token + cached K,V each step so work per step is roughly constant.

2. **What K,V are:** Keys and values from attention (linear projections of hidden state). The cache stores them for all past positions so the model can attend to them without recomputing. The model already knows how to use `past_key_values` when we pass it.

3. **Structure:** Real engines (vLLM, Orca) separate: model/config loading, scheduler, KV cache (or paged cache), and execution. Our refactor mirrors that: model.py = what to load; engine = how we run (with cache); CLI = entry point. Next layers would be a scheduler (continuous batching) and paged KV cache (PagedAttention-style).

4. **Why inference engines exist:** To serve many users with low latency and high throughput. That means: KV cache (fast decode), then batching, paged memory, custom kernels, CUDA graphs, etc. We built the first step (cache); the rest are incremental improvements on this architecture.

## How to Run

From repo root (with venv activated):

```bash
# Generate (uses KV cache by default)
python tiny-inference/main.py --prompt "The capital of France is" --max-new-tokens 20

# Disable cache (slower, for debugging)
python tiny-inference/main.py --prompt "Hello" --no-cache

# Benchmark no-cache vs with-cache
python tiny-inference/benchmark.py
```

Download the model once: `python tiny-inference/download_model.py` (saves to `model/`).

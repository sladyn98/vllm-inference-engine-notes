"""
Benchmark: time generation with and without KV cache using the engine.
Same prompt and max_new_tokens for both; compare total time and tokens/sec.
"""
import time

from engine import generate, get_device
from model import load_model_and_tokenizer, get_load_path

PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 10


def main():
    device = get_device()
    print(f"Device: {device}")
    print(f"Loading from: {get_load_path()}")
    model, tokenizer = load_model_and_tokenizer(device)

    print(f"\nBenchmark: prompt={PROMPT!r}, max_new_tokens={MAX_NEW_TOKENS}")
    print("-" * 50)

    # No cache
    start = time.perf_counter()
    gen_no = generate(model, tokenizer, PROMPT, MAX_NEW_TOKENS, use_cache=False)
    elapsed_no = time.perf_counter() - start
    n_no = len(gen_no)
    tps_no = n_no / elapsed_no if elapsed_no > 0 else 0
    print(f"No cache:    {elapsed_no:.3f}s, {n_no} tokens, {tps_no:.2f} tok/s")

    # With cache
    start = time.perf_counter()
    gen_yes = generate(model, tokenizer, PROMPT, MAX_NEW_TOKENS, use_cache=True)
    elapsed_yes = time.perf_counter() - start
    n_yes = len(gen_yes)
    tps_yes = n_yes / elapsed_yes if elapsed_yes > 0 else 0
    print(f"With cache:  {elapsed_yes:.3f}s, {n_yes} tokens, {tps_yes:.2f} tok/s")

    print("-" * 50)
    if gen_no == gen_yes:
        print("Outputs match (same token ids).")
    else:
        print("Outputs differ (token ids): no_cache vs with_cache")
    speedup = elapsed_no / elapsed_yes if elapsed_yes > 0 else 0
    print(f"Speedup (with cache): {speedup:.2f}x")


if __name__ == "__main__":
    main()

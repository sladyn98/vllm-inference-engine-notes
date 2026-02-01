"""
CLI: entry point for the inference engine.
Usage: python tiny-inference/cli.py [--prompt PROMPT] [--max-new-tokens N] [--no-cache]
Or: python tiny-inference/main.py
"""
import argparse

from engine import generate, get_device
from model import load_model_and_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Tiny inference engine: generate from a prompt.")
    parser.add_argument("--prompt", type=str, default="The capital of France is", help="Input prompt")
    parser.add_argument("--max-new-tokens", type=int, default=20, help="Max new tokens to generate")
    parser.add_argument("--no-cache", action="store_true", help="Disable KV cache (slower, for debugging)")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    print(f"Loading model...")
    model, tokenizer = load_model_and_tokenizer(device)
    print(f"Generating (max_new_tokens={args.max_new_tokens}, use_cache={not args.no_cache})...")
    print(f"Prompt: {args.prompt!r}\n")

    generated_ids = generate(
        model, tokenizer, args.prompt, args.max_new_tokens, use_cache=not args.no_cache
    )
    full_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"][0].tolist() + generated_ids
    full_text = tokenizer.decode(full_ids)
    print(f"Output: {full_text!r}")


if __name__ == "__main__":
    main()

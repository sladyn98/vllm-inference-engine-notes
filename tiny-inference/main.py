"""
Minimal inference: load a model and verify it runs.
Loads from ../model if present, otherwise from Hugging Face Hub.
"""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def main():
    if LOCAL_MODEL_DIR.exists() and (LOCAL_MODEL_DIR / "config.json").exists():
        load_path = str(LOCAL_MODEL_DIR)
        print(f"Loading from local: {load_path}")
    else:
        load_path = MODEL_NAME
        print(f"Loading from Hugging Face: {load_path}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(load_path)
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(load_path)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded successfully! Parameters: {n_params:,}")

    # Autoregressive loop: each forward sees full sequence so far, we append next token
    prompt = "The quick brown"
    max_new_tokens = 10
    eos_token_id = tokenizer.eos_token_id

    print(f"\nGenerating (max_new_tokens={max_new_tokens}): \"{prompt}\"")
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]  # (1, seq_len)
    generated_ids = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            outputs = model(input_ids)
            logits = outputs.logits  # (1, seq_len, vocab_size)
            next_token_id = logits[0, -1, :].argmax().item()
            generated_ids.append(next_token_id)
            token_str = tokenizer.decode([next_token_id])
            print(f"  step {step + 1}: {token_str!r} (id={next_token_id})")
            if next_token_id == eos_token_id:
                break
            input_ids = torch.cat([input_ids, torch.tensor([[next_token_id]])], dim=1)

    full_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist() + generated_ids
    full_text = tokenizer.decode(full_ids)
    print(f"\nFull output: {full_text!r}")


if __name__ == "__main__":
    main()

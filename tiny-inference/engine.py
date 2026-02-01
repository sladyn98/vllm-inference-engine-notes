"""
Inference engine: runs generation with optional KV cache.
Uses model and tokenizer (loaded via model.py); owns the generation loop.
"""
import torch

from kv_cache import KVCache


def get_device():
    """Use M1/M2 GPU (MPS) if available, else CPU."""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def generate(model, tokenizer, prompt: str, max_new_tokens: int, use_cache: bool = True):
    """
    Generate token ids for prompt. Returns list of generated token ids (excluding prompt).
    use_cache=True: prefill once, then decode one token at a time with KV cache (faster).
    use_cache=False: full sequence each step (for benchmarking baseline).
    """
    eos_token_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    generated_ids = []

    if use_cache:
        return _generate_with_cache(model, tokenizer, prompt, max_new_tokens, device, eos_token_id, generated_ids)
    return _generate_no_cache(model, tokenizer, prompt, max_new_tokens, device, eos_token_id, generated_ids)


def _generate_no_cache(model, tokenizer, prompt, max_new_tokens, device, eos_token_id, generated_ids):
    """Full sequence each step."""
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids)
            next_token_id = outputs.logits[0, -1, :].argmax().item()
            generated_ids.append(next_token_id)
            if next_token_id == eos_token_id:
                break
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_token_id]], device=device, dtype=input_ids.dtype)],
                dim=1,
            )
    return generated_ids


def _generate_with_cache(model, tokenizer, prompt, max_new_tokens, device, eos_token_id, generated_ids):
    """Prefill once, then decode one token at a time with past_key_values."""
    cache = KVCache()
    with torch.no_grad():
        # Prefill
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        outputs = model(input_ids, past_key_values=cache.get(), use_cache=True)
        next_token_id = outputs.logits[0, -1, :].argmax().item()
        generated_ids.append(next_token_id)
        cache.update(outputs.past_key_values)
        if next_token_id == eos_token_id:
            return generated_ids

        # Decode
        for _ in range(max_new_tokens - 1):
            input_ids = torch.tensor([[next_token_id]], device=device, dtype=torch.long)
            outputs = model(input_ids, past_key_values=cache.get(), use_cache=True)
            next_token_id = outputs.logits[0, -1, :].argmax().item()
            generated_ids.append(next_token_id)
            cache.update(outputs.past_key_values)
            if next_token_id == eos_token_id:
                break
    return generated_ids

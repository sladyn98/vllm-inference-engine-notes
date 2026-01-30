"""
Download an open-source model and save it to ../model for local loading.
Run once: python download_model.py
"""
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SAVE_DIR = Path(__file__).resolve().parent.parent / "model"


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    print(f"Saving to {SAVE_DIR}...")
    tokenizer.save_pretrained(SAVE_DIR)
    model.save_pretrained(SAVE_DIR)
    print("Done.")


if __name__ == "__main__":
    main()

"""
Model config and loading. Single place that defines which model we use.
"""
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def get_load_path() -> str:
    """Path to load from: local dir if present, else Hugging Face Hub."""
    if LOCAL_MODEL_DIR.exists() and (LOCAL_MODEL_DIR / "config.json").exists():
        return str(LOCAL_MODEL_DIR)
    return MODEL_NAME


def load_model_and_tokenizer(device=None):
    """Load model and tokenizer from get_load_path(). Optionally move model to device."""
    load_path = get_load_path()
    tokenizer = AutoTokenizer.from_pretrained(load_path)
    model = AutoModelForCausalLM.from_pretrained(load_path)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, tokenizer

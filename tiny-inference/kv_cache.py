"""
KV cache: holds past_key_values so we can pass only the new token each step.
"""
from typing import Any, Optional


class KVCache:
    """Holds the past_key_values tuple returned by the model; update after each forward."""

    def __init__(self) -> None:
        self._past_key_values: Optional[Any] = None

    def get(self) -> Optional[Any]:
        """Return current cache for model(..., past_key_values=cache.get())."""
        return self._past_key_values

    def update(self, past_key_values: Optional[Any]) -> None:
        """Update cache from model outputs (outputs.past_key_values)."""
        self._past_key_values = past_key_values

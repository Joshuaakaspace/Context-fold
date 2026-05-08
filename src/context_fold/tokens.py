"""Tokenizer wrapper. Uses tiktoken when available, falls back to a
whitespace-based estimator so the library still works without optional deps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Tokenizer:
    name: str
    _encoder: Optional[object] = None

    def count(self, text: str) -> int:
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        # Fallback: ~1.3 tokens per whitespace word, rounded up.
        words = text.split()
        if not words:
            return 0
        return max(1, int(len(words) * 1.3 + 0.5))


def default_tokenizer(model: str = "gpt-4o") -> Tokenizer:
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return Tokenizer(name=f"tiktoken:{model}", _encoder=enc)
    except Exception:
        return Tokenizer(name="whitespace-fallback", _encoder=None)

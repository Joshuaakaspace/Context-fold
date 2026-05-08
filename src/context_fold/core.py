"""Core folding logic.

A ContextFolder maintains a registry of content blocks it has seen across
turns of an agent conversation. Calling fold() on a list of blocks returns
the same blocks except that any repeat occurrence of a previously seen block
is replaced with a short reference marker. Calling unfold() reverses the
substitution, restoring the original text.

This is intended to sit in front of an LLM call, shrinking the input prompt
without losing information that the model can request back via tool calls
or that the agent runtime can splice back in on demand.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .tokens import Tokenizer, default_tokenizer


REF_PATTERN = re.compile(r"\[\[ref:(R\d+)\s+previously shown\]\]")
REF_HEADER_PATTERN = re.compile(r"^\[\[ref:(R\d+)\]\]\n")


@dataclass
class FoldStats:
    original_tokens: int
    folded_tokens: int
    blocks_total: int
    blocks_folded: int

    @property
    def saved_tokens(self) -> int:
        return self.original_tokens - self.folded_tokens

    @property
    def saved_fraction(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return self.saved_tokens / self.original_tokens


@dataclass
class _Entry:
    ref_id: str
    text: str
    first_seen_turn: int
    hits: int = 0


@dataclass
class ContextFolder:
    """Detects repeated content blocks across turns and replaces them with refs.

    min_tokens: blocks shorter than this are never folded. Refs cost a few
    tokens themselves, so folding a tiny block is a net loss.
    tokenizer: optional Tokenizer. Defaults to tiktoken cl100k_base when
    tiktoken is installed, otherwise a whitespace estimator.
    """

    min_tokens: int = 20
    tokenizer: Tokenizer = field(default_factory=default_tokenizer)

    _registry: Dict[str, _Entry] = field(default_factory=dict)
    _by_ref: Dict[str, _Entry] = field(default_factory=dict)
    _counter: int = 0
    _turn: int = 0

    def fold(self, blocks: List[str]) -> Tuple[List[str], FoldStats]:
        """Fold one turn's worth of blocks. Updates internal state."""
        self._turn += 1
        out: List[str] = []
        original_tokens = 0
        folded_tokens = 0
        blocks_folded = 0

        for block in blocks:
            n_tokens = self.tokenizer.count(block)
            original_tokens += n_tokens

            if n_tokens < self.min_tokens:
                out.append(block)
                folded_tokens += n_tokens
                continue

            digest = hashlib.sha256(block.encode("utf-8")).hexdigest()
            entry = self._registry.get(digest)
            if entry is not None:
                entry.hits += 1
                marker = f"[[ref:{entry.ref_id} previously shown]]"
                out.append(marker)
                folded_tokens += self.tokenizer.count(marker)
                blocks_folded += 1
            else:
                self._counter += 1
                ref_id = f"R{self._counter}"
                entry = _Entry(ref_id=ref_id, text=block, first_seen_turn=self._turn)
                self._registry[digest] = entry
                self._by_ref[ref_id] = entry
                tagged = f"[[ref:{ref_id}]]\n{block}"
                out.append(tagged)
                folded_tokens += self.tokenizer.count(tagged)

        stats = FoldStats(
            original_tokens=original_tokens,
            folded_tokens=folded_tokens,
            blocks_total=len(blocks),
            blocks_folded=blocks_folded,
        )
        return out, stats

    def unfold(self, blocks: List[str]) -> List[str]:
        """Reverse fold(). Restores original block contents from registry."""
        out: List[str] = []
        for block in blocks:
            stripped = block.strip()
            m = REF_PATTERN.fullmatch(stripped)
            if m:
                ref_id = m.group(1)
                entry = self._by_ref.get(ref_id)
                out.append(entry.text if entry is not None else block)
                continue
            out.append(REF_HEADER_PATTERN.sub("", block, count=1))
        return out

    def lookup(self, ref_id: str) -> Optional[str]:
        """Return the original text for a ref id, or None if unknown."""
        entry = self._by_ref.get(ref_id)
        return entry.text if entry is not None else None

    def reset(self) -> None:
        self._registry.clear()
        self._by_ref.clear()
        self._counter = 0
        self._turn = 0

    @property
    def registry_size(self) -> int:
        return len(self._registry)

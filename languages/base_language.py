"""Base interface for language-specific text normalization, vocabulary, and tokenization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class BaseLanguage(ABC):
    """Abstract base class for VITS language plugins."""

    code: str = ""
    name: str = ""

    @property
    @abstractmethod
    def symbols(self) -> list[str]:
        """Ordered list of vocabulary symbols (index 0 must be pad/blank)."""

    @property
    def vocab_size(self) -> int:
        return len(self.symbols)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def symbol_to_id(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.symbols)}

    @property
    def id_to_symbol(self) -> dict[int, str]:
        return {i: s for i, s in enumerate(self.symbols)}

    @abstractmethod
    def normalize(self, text: str) -> str:
        """Normalize raw input text (Unicode, punctuation, whitespace)."""

    def clean(self, text: str, cleaner_names: Sequence[str] | None = None) -> str:
        """Clean text for training or inference."""
        return self.normalize(text)

    def detect_unknown_chars(self, text: str) -> list[str]:
        """Return sorted unique characters in normalized text not in vocabulary."""
        normalized = self.normalize(text)
        vocab = self.symbol_to_id
        return sorted({ch for ch in normalized if ch not in vocab})

    def text_to_sequence(self, text: str, cleaner_names: Sequence[str] | None = None) -> list[int]:
        cleaned = self.clean(text, cleaner_names)
        return self.cleaned_text_to_sequence(cleaned)

    def cleaned_text_to_sequence(self, cleaned_text: str) -> list[int]:
        vocab = self.symbol_to_id
        unknown = [ch for ch in cleaned_text if ch not in vocab]
        if unknown:
            raise ValueError(
                f"[{self.code}] Unsupported characters in text: {sorted(set(unknown))}"
            )
        return [vocab[ch] for ch in cleaned_text]

    def sequence_to_text(self, sequence: Sequence[int]) -> str:
        inv = self.id_to_symbol
        return "".join(inv[i] for i in sequence if i in inv)

"""Amharic language implementation for VITS."""

from __future__ import annotations

from typing import Sequence

from languages.amharic.cleaner import amharic_cleaners
from languages.amharic.normalizer import normalize_amharic
from languages.amharic.symbols import symbols as AMHARIC_SYMBOLS
from languages.base_language import BaseLanguage


class AmharicLanguage(BaseLanguage):
    code = "am"
    name = "Amharic"

    @property
    def symbols(self) -> list[str]:
        return AMHARIC_SYMBOLS

    def normalize(self, text: str) -> str:
        return normalize_amharic(text)

    def clean(self, text: str, cleaner_names: Sequence[str] | None = None) -> str:
        if not cleaner_names:
            return amharic_cleaners(text)
        out = text
        for name in cleaner_names:
            if name in ("amharic_cleaners", "amharic_cleaner"):
                out = amharic_cleaners(out)
            else:
                raise ValueError(f"Unknown Amharic cleaner: {name}")
        return out

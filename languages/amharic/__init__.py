"""Amharic language package."""

from languages.amharic.tokenizer import AmharicLanguage
from languages.registry import register_language

register_language(AmharicLanguage())

__all__ = ["AmharicLanguage"]

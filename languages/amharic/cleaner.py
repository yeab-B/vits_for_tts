"""Amharic text cleaners."""

from languages.amharic.normalizer import normalize_amharic


def amharic_cleaners(text: str) -> str:
    """Standard Amharic cleaner preserving Ethiopic characters, punctuation, and digits."""
    return normalize_amharic(text)

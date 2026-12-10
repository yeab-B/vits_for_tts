"""Amharic text normalization utilities."""

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d]")

_CHAR_REPLACEMENTS = str.maketrans({
    "“": '"',
    "”": '"',
    "„": '"',
    "«": '"',
    "»": '"',
    "‹": '"',
    "›": '"',
    "‘": "'",
    "’": "'",
    "‚": "'",
    "–": "-",
    "—": "-",
    "−": "-",
})


def normalize_amharic(text: str) -> str:
    """Apply NFC normalization, strip zero-width/BOM artifacts, normalize quotes/dashes, collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.translate(_CHAR_REPLACEMENTS)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text

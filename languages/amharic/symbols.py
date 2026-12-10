"""Amharic (Ethiopic) character vocabulary for VITS."""

import unicodedata

_PAD = "_"
_SPACE = " "
_PUNCTUATION = ";:,.!?-()/\"'"
_ETHIOPIC_PUNCTUATION = "፡።፣፤፥፦፧፨"
_DIGITS = "0123456789"

# All assigned Ethiopic syllables/numerals in Unicode Ethiopic block (U+1200..U+137C)
# excluding Ethiopic punctuation already listed in _ETHIOPIC_PUNCTUATION.
_ETHIOPIC_CHARS = [
    chr(cp)
    for cp in range(0x1200, 0x137D)
    if unicodedata.category(chr(cp))[0] != "C" and chr(cp) not in _ETHIOPIC_PUNCTUATION
]

symbols = (
    [_PAD, _SPACE]
    + list(_PUNCTUATION)
    + list(_ETHIOPIC_PUNCTUATION)
    + list(_DIGITS)
    + _ETHIOPIC_CHARS
)

# Deduplicate while preserving order
symbols = list(dict.fromkeys(symbols))
SPACE_ID = symbols.index(_SPACE)

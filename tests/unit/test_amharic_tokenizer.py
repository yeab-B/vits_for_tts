import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import commons
from text import (
    get_symbols,
    text_to_sequence_for_language,
    cleaned_text_to_sequence_for_language,
)
from languages import get_language


class TestAmharicTokenizer(unittest.TestCase):
    def setUp(self):
        self.am = get_language("am")

    def test_roundtrip_tokenization(self):
        sample = "ኢትዮጵያ ውብ ሀገር ናት።"
        ids = text_to_sequence_for_language(sample, ["amharic_cleaners"], "am")
        self.assertTrue(len(ids) > 0)
        self.assertEqual(self.am.sequence_to_text(ids), sample)

    def test_cleaned_sequence_and_blank_insertion(self):
        sample = "ሰላም"
        ids = cleaned_text_to_sequence_for_language(sample, "am")
        blanked = commons.intersperse(ids, 0)
        self.assertEqual(len(blanked), len(ids) * 2 + 1)
        self.assertEqual(blanked[0], 0)
        self.assertEqual(blanked[-1], 0)

    def test_unknown_character_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self.am.cleaned_text_to_sequence("ሰላም xyz")
        self.assertIn("Unsupported characters", str(ctx.exception))

    def test_get_symbols_matches_am_vocab(self):
        syms = get_symbols("am")
        self.assertEqual(len(syms), self.am.vocab_size)
        self.assertEqual(syms[0], "_")


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from languages.amharic.normalizer import normalize_amharic


class TestAmharicNormalizer(unittest.TestCase):
    def test_nfc_and_bom_stripping(self):
        raw = "\ufeffሰላም\u200b  ዓለም።"
        self.assertEqual(normalize_amharic(raw), "ሰላም ዓለም።")

    def test_smart_quotes_and_dashes(self):
        raw = "“አዲስ” ‘አበባ’ — 2026"
        self.assertEqual(normalize_amharic(raw), '"አዲስ" \'አበባ\' - 2026')

    def test_empty_and_whitespace(self):
        self.assertEqual(normalize_amharic(""), "")
        self.assertEqual(normalize_amharic("   \t\n  "), "")


if __name__ == "__main__":
    unittest.main()

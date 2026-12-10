import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from languages.amharic.symbols import symbols, SPACE_ID


class TestAmharicSymbols(unittest.TestCase):
    def test_unique_ordered_symbols(self):
        self.assertEqual(len(symbols), len(set(symbols)))
        self.assertEqual(symbols[0], "_")
        self.assertEqual(symbols[SPACE_ID], " ")

    def test_ethiopic_core_coverage(self):
        for ch in ["ሀ", "ለ", "መ", "ሰ", "ረ", "ሸ", "ቀ", "በ", "ተ", "ቸ", "ነ", "አ", "ከ", "ወ", "ዘ", "የ", "ደ", "ገ", "ጠ", "ጨ", "ጰ", "ጸ", "ፈ", "ፐ", "፡", "።"]:
            self.assertIn(ch, symbols)


if __name__ == "__main__":
    unittest.main()

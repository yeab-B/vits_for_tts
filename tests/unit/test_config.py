import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils


class TestConfigValidation(unittest.TestCase):
    def test_amharic_base_config_valid(self):
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        self.assertTrue(utils.validate_config(hps))
        self.assertEqual(hps.data.language, "am")
        self.assertEqual(hps.data.sampling_rate, 16000)

    def test_invalid_hop_length_fails(self):
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        hps.data.hop_length = 128  # does not match prod(upsample_rates) == 256
        with self.assertRaises(ValueError):
            utils.validate_config(hps)

    def test_invalid_language_fails(self):
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        hps.data.language = "nonexistent_lang"
        with self.assertRaises(ValueError):
            utils.validate_config(hps)


if __name__ == "__main__":
    unittest.main()

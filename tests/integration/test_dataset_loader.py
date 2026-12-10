import sys
import tempfile
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils
from data_utils import TextAudioSpeakerLoader


class TestDatasetLoader(unittest.TestCase):
    def test_real_amharic_dataset_loader(self):
        val_manifest = ROOT / "prepared_amharic" / "val_filelist.txt"
        if not val_manifest.is_file():
            self.skipTest("prepared_amharic/val_filelist.txt not generated yet")
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        ds = TextAudioSpeakerLoader(str(val_manifest), hps.data)
        self.assertGreater(len(ds), 0)
        text, spec, wav, sid = ds[0]
        self.assertEqual(text.ndim, 1)
        self.assertEqual(spec.shape[0], hps.data.filter_length // 2 + 1)
        self.assertEqual(wav.shape[0], 1)
        self.assertEqual(sid.shape, (1,))
        self.assertTrue(torch.isfinite(spec).all())
        self.assertTrue(torch.isfinite(wav).all())

    def test_missing_audio_raises_file_not_found(self):
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as tmp:
            tmp.write("/nonexistent/path/missing.wav|0|ሰላም\n")
            tmp.flush()
            with self.assertRaises(FileNotFoundError):
                TextAudioSpeakerLoader(tmp.name, hps.data)


if __name__ == "__main__":
    unittest.main()

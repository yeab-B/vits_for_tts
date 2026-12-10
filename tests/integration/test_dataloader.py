import sys
import unittest
from pathlib import Path
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils
from data_utils import TextAudioSpeakerLoader, TextAudioSpeakerCollate


class TestDataLoader(unittest.TestCase):
    def test_dataloader_batching_and_padding(self):
        val_manifest = ROOT / "prepared_amharic" / "val_filelist.txt"
        if not val_manifest.is_file():
            self.skipTest("prepared_amharic/val_filelist.txt not generated yet")
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        ds = TextAudioSpeakerLoader(str(val_manifest), hps.data)
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=TextAudioSpeakerCollate())
        batch = next(iter(loader))
        x, x_lengths, spec, spec_lengths, y, y_lengths, sid = batch
        self.assertEqual(x.shape[0], 2)
        self.assertEqual(spec.shape[0], 2)
        self.assertEqual(y.shape[0], 2)
        self.assertEqual(sid.shape, (2,))
        self.assertGreaterEqual(x_lengths[0], 1)
        self.assertGreaterEqual(spec_lengths[0], spec_lengths[1])  # sorted descending


if __name__ == "__main__":
    unittest.main()

import sys
import tempfile
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train
import utils
from models import SynthesizerTrn
from text import get_symbols


class TestCheckpointSaveAndResume(unittest.TestCase):
    def test_checkpoint_save_load_and_scheduler_resume(self):
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        vocab = get_symbols("am")
        net_g = SynthesizerTrn(
            len(vocab),
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **dict(hps.model),
        )
        optim_g = torch.optim.AdamW(net_g.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = str(Path(td) / "G_10.pth")
            utils.save_checkpoint(net_g, optim_g, hps.train.learning_rate, 3, ckpt_path, global_step=10)

            net_g2 = SynthesizerTrn(
                len(vocab),
                hps.data.filter_length // 2 + 1,
                hps.train.segment_size // hps.data.hop_length,
                n_speakers=hps.data.n_speakers,
                **dict(hps.model),
            )
            optim_g2 = torch.optim.AdamW(net_g2.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
            _, _, _, epoch_str = utils.load_checkpoint(ckpt_path, net_g2, optim_g2)
            self.assertEqual(epoch_str, 3)

            ckpt_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt_raw["global_step"], 10)

            # Verify ExponentialLR resume at epoch_str >= 2 does not raise KeyError: 'initial_lr'
            sched = train._build_scheduler(optim_g2, hps.train.lr_decay, epoch_str)
            sched.step()


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils
from models import SynthesizerTrn, MultiPeriodDiscriminator
from text import get_symbols


class TestModelForward(unittest.TestCase):
    def _run_forward(self, n_speakers, gin_channels):
        torch.manual_seed(1234)
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        model_kwargs = dict(hps.model)
        model_kwargs["gin_channels"] = gin_channels
        vocab = get_symbols("am")

        net_g = SynthesizerTrn(
            len(vocab),
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=n_speakers,
            **model_kwargs,
        )
        net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)

        b, t_text, t_spec = 2, 15, 40
        x = torch.randint(0, len(vocab), (b, t_text))
        x_lengths = torch.LongTensor([t_text, t_text - 2])
        spec = torch.randn(b, hps.data.filter_length // 2 + 1, t_spec)
        spec_lengths = torch.LongTensor([t_spec, t_spec - 4])
        sid = torch.LongTensor([0, min(1, max(0, n_speakers - 1))]) if n_speakers > 1 else None

        y_hat, l_length, attn, ids_slice, x_mask, z_mask, latents = net_g(
            x, x_lengths, spec, spec_lengths, sid=sid
        )
        self.assertEqual(y_hat.shape, (b, 1, hps.train.segment_size))
        self.assertTrue(torch.isfinite(y_hat).all())
        self.assertTrue(torch.isfinite(l_length).all())

        y_real = torch.randn(b, 1, hps.train.segment_size)
        y_dr, y_dg, fmap_r, fmap_g = net_d(y_real, y_hat)
        self.assertEqual(len(y_dr), len(y_dg))
        self.assertEqual(len(fmap_r), len(fmap_g))

    def test_single_speaker_zero(self):
        self._run_forward(0, 0)

    def test_single_speaker_one(self):
        self._run_forward(1, 0)

    def test_multi_speaker_amharic(self):
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        self._run_forward(hps.data.n_speakers, hps.model.gin_channels)


if __name__ == "__main__":
    unittest.main()

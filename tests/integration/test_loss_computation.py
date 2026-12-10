import sys
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import commons
import losses
import mel_processing
import utils
from models import SynthesizerTrn, MultiPeriodDiscriminator
from text import get_symbols


class TestLossAndBackward(unittest.TestCase):
    def test_losses_and_parameter_updates(self):
        torch.manual_seed(1234)
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        vocab = get_symbols("am")

        net_g = SynthesizerTrn(
            len(vocab),
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **dict(hps.model),
        )
        net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
        optim_g = torch.optim.AdamW(net_g.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
        optim_d = torch.optim.AdamW(net_d.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)

        b, t_text, t_spec = 2, 15, 40
        x = torch.randint(0, len(vocab), (b, t_text))
        x_lengths = torch.LongTensor([t_text, t_text - 2])
        y_wav = torch.randn(b, 1, t_spec * hps.data.hop_length) * 0.1
        spec = torch.abs(torch.randn(b, hps.data.filter_length // 2 + 1, t_spec)) + 1e-3
        spec_lengths = torch.LongTensor([t_spec, t_spec - 2])
        sid = torch.LongTensor([0, 1])

        before_g = net_g.enc_p.emb.weight.detach().clone()
        before_d = next(net_d.parameters()).detach().clone()

        y_hat, l_length, attn, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
            x, x_lengths, spec, spec_lengths, sid=sid
        )
        mel = mel_processing.spec_to_mel_torch(
            spec, hps.data.filter_length, hps.data.n_mel_channels,
            hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax
        )
        y_mel = commons.slice_segments(mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
        y_hat_mel = mel_spectrogram_torch = mel_processing.mel_spectrogram_torch(
            y_hat.squeeze(1).float(), hps.data.filter_length, hps.data.n_mel_channels,
            hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
            hps.data.mel_fmin, hps.data.mel_fmax
        )
        y_slice = commons.slice_segments(y_wav, ids_slice * hps.data.hop_length, hps.train.segment_size)

        # Discriminator step
        y_dr, y_dg, _, _ = net_d(y_slice, y_hat.detach())
        loss_disc, _, _ = losses.discriminator_loss(y_dr, y_dg)
        self.assertTrue(torch.isfinite(loss_disc))
        optim_d.zero_grad()
        loss_disc.backward()
        optim_d.step()

        # Generator step
        y_dr, y_dg, fmap_r, fmap_g = net_d(y_slice, y_hat)
        loss_dur = torch.sum(l_length.float())
        loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
        loss_kl = losses.kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
        loss_fm = losses.feature_loss(fmap_r, fmap_g)
        loss_gen, _ = losses.generator_loss(y_dg)
        loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl

        for val in (loss_dur, loss_mel, loss_kl, loss_fm, loss_gen, loss_gen_all):
            self.assertTrue(torch.isfinite(val))

        optim_g.zero_grad()
        loss_gen_all.backward()
        optim_g.step()

        self.assertFalse(torch.equal(before_g, net_g.enc_p.emb.weight))
        self.assertFalse(torch.equal(before_d, next(net_d.parameters())))


if __name__ == "__main__":
    unittest.main()

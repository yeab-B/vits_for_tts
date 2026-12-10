import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mel_processing import spectrogram_torch, spec_to_mel_torch, mel_spectrogram_torch


class TestAudioProcessing(unittest.TestCase):
    def test_spectrogram_and_mel_shapes(self):
        sr = 16000
        n_fft = 1024
        hop = 256
        win = 1024
        n_mels = 80
        wav = torch.randn(1, sr) * 0.1  # 1 second

        spec = spectrogram_torch(wav, n_fft, sr, hop, win, center=False)
        mel_from_spec = spec_to_mel_torch(spec, n_fft, n_mels, sr, 0.0, 8000.0)
        mel_direct = mel_spectrogram_torch(wav, n_fft, n_mels, sr, hop, win, 0.0, 8000.0, center=False)

        self.assertEqual(spec.shape[1], n_fft // 2 + 1)
        self.assertEqual(mel_from_spec.shape, mel_direct.shape)
        self.assertEqual(mel_direct.shape[1], n_mels)
        self.assertTrue(torch.isfinite(spec).all())
        self.assertTrue(torch.isfinite(mel_direct).all())


if __name__ == "__main__":
    unittest.main()

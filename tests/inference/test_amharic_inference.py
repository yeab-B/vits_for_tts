import sys
import tempfile
import unittest
import wave
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import commons
import utils
from languages import get_language
from models import SynthesizerTrn


class TestAmharicInference(unittest.TestCase):
    def test_amharic_inference_produces_valid_wav(self):
        torch.manual_seed(1234)
        hps = utils.get_hparams_from_file(str(ROOT / "configs" / "amharic_base.json"))
        am = get_language("am")
        net_g = SynthesizerTrn(
            am.vocab_size,
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **dict(hps.model),
        )
        net_g.eval()

        sentence = "ኢትዮጵያ ውብ ሀገር ናት።"
        seq = commons.intersperse(am.text_to_sequence(sentence, ["amharic_cleaners"]), 0)
        x_tst = torch.LongTensor(seq).unsqueeze(0)
        x_len = torch.LongTensor([len(seq)])
        sid = torch.LongTensor([0])

        with torch.no_grad():
            audio = net_g.infer(x_tst, x_len, sid=sid, noise_scale=0.667, noise_scale_w=0.8, length_scale=1.0)[0][0, 0].cpu().numpy()

        self.assertGreater(audio.shape[0], 0)
        self.assertTrue(np.isfinite(audio).all())

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
            wavfile.write(tmp.name, hps.data.sampling_rate, pcm16)
            with wave.open(tmp.name, "rb") as wf:
                self.assertEqual(wf.getframerate(), hps.data.sampling_rate)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertGreater(wf.getnframes(), 0)


if __name__ == "__main__":
    unittest.main()

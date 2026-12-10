# Kaggle & Local Debugging Report

## 1. Local Environment & Repository Verification
- **Repository**: `https://github.com/yeab-B/vits_for_tts.git` (branch `main`).
- **Local Python/PyTorch**: Python `3.14.10`, PyTorch `2.15.0+cu132`, GCC `16.2.1` (no local GPU; `torch.cuda.is_available() == False`).

## 2. Issues Found and Resolved During This Stage

### Issue 1: Missing & Corrupted Audio Files in `CAC_DA_TTS_am_augmented.csv`
- **Root cause**: Out of `38,439` metadata rows, `9,790` WAV paths do not exist on disk and `733` files are non-RIFF/corrupted (`file does not start with RIFF id`).
- **Fix**: Implemented `scripts/validate_amharic_dataset.py` and filtering in `scripts/prepare_amharic_dataset.py` so missing/corrupted files are reported and excluded from manifests without deleting original data.
- **Verification**: Validated `27,916` readable WAVs (`52.455` hours).

### Issue 2: Mixed Sample Rates (`16 kHz`, `48 kHz`, `44.1 kHz`) & Multi-Channel WAVs
- **Root cause**: `26,405` files are `16,000 Hz`, `1,466` are `48,000 Hz`, and `45` are `44,100 Hz`; `45` files have 2 or 3 channels. `data_utils.py` raises `ValueError` on sample-rate mismatch and expects 1D mono tensors.
- **Fix**: Configured `configs/amharic_base.json` to `16000 Hz` (`mel_fmax: 8000.0`), added automatic resampling/downmixing to `16 kHz mono 16-bit PCM` in `scripts/prepare_amharic_dataset.py`, and added mono downmix safety in `data_utils.py`.

### Issue 3: Stray BOM (`\ufeff`) & Smart Quotes in Amharic Transcriptions
- **Root cause**: Dataset inspection revealed `3` occurrences of `\ufeff` and smart quotes/dashes (`“”`, `‘’`, `–`, `‹›`, `«»`).
- **Fix**: Implemented `languages/amharic/normalizer.py` with NFC normalization, zero-width/BOM stripping, quote/dash normalization, and whitespace collapsing.
- **Verification**: `0` unknown characters across all `38,439` rows in `CAC_DA_TTS_am_augmented.csv`.

### Issue 4: Single-Speaker Subset Edge Case in `SynthesizerTrn`
- **Root cause**: `models.py` creates `self.emb_g` only when `n_speakers > 1`, but `forward`/`infer` check `if self.n_speakers > 0:`.
- **Verification**: Full dataset has `165` speaker folders (`n_speakers > 1`), and `train_ms.py` + `configs/amharic_base.json` use multi-speaker mode (`n_speakers: 165`, `gin_channels: 256`).

## 3. Pending Kaggle GPU Checks
- Actual CUDA execution (`CELL 4`–`CELL 24` in `notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb`) is **NOT TESTED** locally because no GPU is attached to this machine. Run the notebook on Kaggle with GPU enabled to execute and log CUDA training.

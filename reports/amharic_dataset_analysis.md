# Amharic TTS Dataset Analysis Report

**Dataset**: `amharic_dataset/CAC_DA_TTS_am_augmented.csv` + `amharic_dataset/wav/`  
**Validation Script**: [scripts/validate_amharic_dataset.py](../scripts/validate_amharic_dataset.py)  
**Machine-Readable Report**: [reports/amharic_dataset_validation.json](amharic_dataset_validation.json)

---

## 1. Metadata Summary
- **Columns**: `speaker`, `wav_id`, `transcription`
- **Total metadata records**: `38,439`
- **Valid, readable records**: `27,916` (`72.6%`)
- **Duplicate `(speaker, wav_id)` records**: `0`
- **Empty transcriptions**: `0`
- **Missing audio files**: `9,790` (e.g., `spk7/tr_601_tr07001.wav` and its `_fast`/`_slow` variants)
- **Corrupted / non-RIFF audio files**: `733` (e.g., `spk133/2.wav`: `file does not start with RIFF id`)

## 2. Audio Properties (27,916 Readable Files)
- **Total duration**: `52.455 hours`
- **Duration range**: `1.612 s` (min) to `25.458 s` (max); mean `6.765 s`, median `6.051 s`, 95th percentile `12.771 s`
- **Duration outliers (> 20.0 s)**: `39` files
- **Sampling rates**:
  - `16,000 Hz`: `26,405` files (`94.59%`)
  - `48,000 Hz`: `1,466` files (`5.25%`)
  - `44,100 Hz`: `45` files (`0.16%`)
- **Channels**: `1` (mono): `27,871`, `2` (stereo): `30`, `3`: `15`
- **Bit depth**: `16-bit` (`27,916` files)
- **Silent files (`RMS < 1e-4`)**: `0`
- **Clipped files (`|peak| >= 0.999`)**: `1,416`

## 3. Amharic Text & Character Coverage
- **Transcription length**: min `8`, max `141`, mean `51.71` characters
- **Non-NFC records**: `0`
- **Records with Latin letters**: `0`
- **Records with ASCII digits (`0–9`)**: `33`
- **Unique characters**: `284` total (`258` Ethiopic characters + `26` non-Ethiopic characters including space, punctuation, ASCII digits, and 3 occurrences of stray BOM `\ufeff`)

## 4. Speaker Distribution
- **Unique speakers in CSV**: `198` (multi-speaker dataset)
- **Records per speaker**: min `3`, max `1,569` (`spk111`: 1,569; `spk112`: 744; `spk100–spk109`: 360 each)
- **Speaker directories present on disk**: `165`

## 5. Implications for VITS Configuration & Preprocessing
1. **Sampling Rate = 16,000 Hz** (`mel_fmax = 8000.0`): 94.59% of the dataset is natively 16 kHz. The remaining `48 kHz` and `44.1 kHz` files (and 45 multi-channel files) must be resampled/downmixed to `16 kHz mono` during preprocessing so `data_utils.py` does not raise sample-rate or shape errors.
2. **Multi-Speaker Architecture**: Because the dataset contains >100 speakers, VITS must be configured in multi-speaker mode (`n_speakers` set dynamically from the prepared manifest, `gin_channels = 256`, trained via `train_ms.py`).
3. **Filtering**: Missing (`9,790`) and corrupted (`733`) entries must be excluded during manifest generation, and utterances > `15–20 s` should be filtered to avoid GPU OOM during training.
4. **Text Normalization**: Strip stray `\ufeff` characters, normalize smart quotes/dashes, apply NFC normalization, and handle ASCII digits cleanly so no valid Amharic characters are dropped.
5. **Data Augmentation Split Hygiene**: `_fast` and `_slow` variants share the same base `wav_id` stem; train/val/test splits must group by `(speaker, base_wav_id)` to prevent data leakage between splits.

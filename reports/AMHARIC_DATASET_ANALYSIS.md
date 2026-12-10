# Amharic TTS Dataset Analysis Report

**Dataset**: `amharic_dataset/CAC_DA_TTS_am_augmented.csv` + `amharic_dataset/wav/`  
**Validation Script**: `scripts/validate_amharic_dataset.py`  
**Preparation Script**: `scripts/prepare_amharic_dataset.py`  
**Machine-Readable Report**: `reports/amharic_dataset_validation.json`

---

## 1. Metadata Summary
- **Columns**: `speaker`, `wav_id`, `transcription`
- **Total metadata records**: `38,439`
- **Valid, readable records**: `27,916` (`72.6%`)
- **Prepared valid records (0.3s–15.0s)**: `27,387` (`49.971` hours)
- **Duplicate `(speaker, wav_id)` records**: `0`
- **Empty transcriptions**: `0`
- **Missing audio files**: `9,790`
- **Corrupted / non-RIFF audio files**: `733`
- **Duration outliers (> 15.0s excluded during prep)**: `529`

## 2. Audio Properties (27,916 Readable Files)
- **Total duration (raw readable)**: `52.455 hours` (`49.971 hours` after 15.0s cap)
- **Duration range**: `1.612 s` (min) to `25.458 s` (max); mean `6.765 s`, median `6.051 s`, 95th percentile `12.771 s`
- **Sampling rates (raw)**:
  - `16,000 Hz`: `26,405` files (`94.59%`)
  - `48,000 Hz`: `1,466` files (`5.25%`)
  - `44,100 Hz`: `45` files (`0.16%`)
- **Channels (raw)**: `1` (mono): `27,871`, `2` (stereo): `30`, `3`: `15`
- **Bit depth**: `16-bit`
- **Silent files (`RMS < 1e-4`)**: `0`
- **Clipped files (`|peak| >= 0.999`)**: `1,416`
- **Prepared Audio (`prepared_amharic/wavs_16k/`)**: All `48 kHz`, `44.1 kHz`, and multi-channel files resampled/downmixed to `16,000 Hz` mono 16-bit PCM.

## 3. Amharic Text & Character Coverage
- **Transcription length**: min `8`, max `141`, mean `51.71` characters
- **Non-NFC records**: `0`
- **Records with Latin letters**: `0`
- **Records with ASCII digits (`0–9`)**: `33`
- **Unique characters**: `284` total (`258` Ethiopic + `26` non-Ethiopic including space, punctuation, digits, and 3 stray `\ufeff` BOMs stripped by `normalize_amharic`)
- **Unknown characters after cleaning**: `0`

## 4. Prepared Manifests (`prepared_amharic/`)
- **Speakers**: `165`
- **Train split**: `26,278` utterances (`prepared_amharic/train_filelist.txt`)
- **Validation split**: `552` utterances (`prepared_amharic/val_filelist.txt`)
- **Test split**: `557` utterances (`prepared_amharic/test_filelist.txt`)
- **Split hygiene**: Grouped by `(speaker, base_wav_id)` so `_fast`/`_slow` augmented variants never leak across train/val/test.

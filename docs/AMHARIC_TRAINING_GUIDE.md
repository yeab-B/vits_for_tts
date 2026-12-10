# Amharic VITS Training Guide

## 1. Amharic Text Pipeline (`languages/amharic/`)
- **Normalization (`normalizer.py`)**: Unicode NFC normalization, zero-width/BOM (`\ufeff`, `\u200b-\u200d`) removal, smart-quote/dash normalization, whitespace collapsing.
- **Vocabulary (`symbols.py`)**: Pad (`_`), space, ASCII punctuation/digits, Ethiopic punctuation (`፡።፣፤፥፦፧፨`), and assigned Ethiopic syllables (`U+1200..U+137C`).
- **Tokenization (`base_language.py` / `text/__init__.py`)**: Strict character-to-ID mapping raising explicit `ValueError` on unsupported characters, followed by `commons.intersperse(ids, 0)` when `add_blank: true`.

## 2. Dataset Preparation
```bash
python scripts/prepare_amharic_dataset.py \
  --csv amharic_dataset/CAC_DA_TTS_am_augmented.csv \
  --wav-dir amharic_dataset/wav \
  --output-dir prepared_amharic \
  --update-config configs/amharic_base.json
```
Produces `16,000 Hz` mono 16-bit PCM manifests (`train_filelist.txt`, `val_filelist.txt`, `test_filelist.txt`) grouped by `(speaker, base_wav_id)` to prevent `_fast`/`_slow` leakage.

## 3. Training & Resumption
```bash
python train.py -c configs/amharic_base.json -m amharic_base --language am
```
Re-running the exact same command automatically resumes from the latest `G_*.pth` and `D_*.pth` in `logs/amharic_base/`.

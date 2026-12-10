# Multilingual-Ready Language Extension Guide

## Architecture Overview
Language-specific text processing is isolated in `languages/`, leaving the VITS core (`models.py`, `modules.py`, `attentions.py`, `losses.py`, `commons.py`, `mel_processing.py`, `monotonic_align/`) unchanged.

- `languages/base_language.py`: Defines `BaseLanguage` (`code`, `name`, `symbols`, `normalize`, `clean`, `text_to_sequence`, `sequence_to_text`, `detect_unknown_chars`).
- `languages/registry.py`: `register_language`, `get_language`, `list_languages`. Requesting an unregistered language raises `ValueError` instead of falling back to Amharic.
- `languages/amharic/`: Complete implementation for Amharic (`am`) with `symbols.py`, `normalizer.py`, `cleaner.py`, and `tokenizer.py`.
- `text/__init__.py`, `data_utils.py`, `utils.py`, `train.py`, `train_ms.py`: Resolve vocabulary and text cleaning dynamically via `--language <code>` or `hps.data.language`.

## Current Status
- **Amharic (`am`)**: Fully implemented and tested.
- **Afaan Oromo (`om`)** & **Tigrinya (`ti`)**: Future languages; not yet implemented.
- Note: The current `SynthesizerTrn` model does **not** use language embeddings; it is a single-language (multi-speaker) Amharic model. Adding joint multilingual training later would require adding a language embedding table (`nn.Embedding(n_languages, gin_channels)`) or shared phoneme/character vocabulary.

## How to Add a Future Language (e.g., `om` or `ti`)
1. Create `languages/<lang>/` with `symbols.py`, `normalizer.py`, `cleaner.py`, `tokenizer.py` (subclassing `BaseLanguage`), and `__init__.py` calling `register_language(...)`.
2. Import `languages.<lang>` in `languages/__init__.py`.
3. Create `configs/languages/<lang>.json` and `configs/<lang>_base.json` with `"language": "<code>"`.
4. Add a dataset preparation script and unit tests for normalization, round-trip tokenization, and unknown-character detection.
5. Train using `python train_ms.py -c configs/<lang>_base.json -m <model_name> --language <code>`.

# Project Changelog and Implementation Report

## Stage 1: Python/PyTorch Modernization & Core Repair
- Updated `requirements.txt` for Python 3.10–3.14 and PyTorch >= 2.1.
- Fixed `monotonic_align/setup.py` (`setuptools` instead of `distutils`) and `monotonic_align/__init__.py` (`.core` import).
- Fixed `mel_processing.py` (`torch.stft(..., return_complex=True)` + `torch.view_as_real`, keyword-only `librosa.filters.mel`).
- Fixed `utils.py` (`buffer_rgba()` instead of `tostring_rgb()`/`np.fromstring`, `weights_only=False` in `torch.load`, `logger.warning`).
- Updated `train.py` and `train_ms.py` (`torch.amp.autocast('cuda', ...)`, `GradScaler('cuda', ...)`, valid default `MASTER_PORT='29500'`).

## Stage 2: Amharic Integration, Multilingual-Ready Architecture & Kaggle GPU Pipeline
- **Dataset analysis & validation**: Added `scripts/validate_amharic_dataset.py` and `reports/amharic_dataset_analysis.md` (audited `38,439` records → `27,916` valid `16 kHz`-dominant multi-speaker WAVs, `52.455` hours).
- **Language-separated architecture**: Added `languages/base_language.py`, `languages/registry.py`, and `languages/amharic/` (`382`-symbol vocabulary, NFC + BOM/quote normalizer, `amharic_cleaners`).
- **Configuration**: Added `configs/languages/amharic.json` and `configs/amharic_base.json` (`16000 Hz`, `mel_fmax: 8000.0`, `n_speakers: 165`, `gin_channels: 256`).
- **Preprocessing & initialization**: Added `scripts/prepare_amharic_dataset.py` (leak-free group splitting, automatic `16 kHz mono` resampling) and `scripts/initialize_amharic_finetuning.py` (scratch / pretrained adaptation / resume).
- **Language-aware training**: Updated `text/__init__.py`, `data_utils.py`, `utils.py`, `train.py`, and `train_ms.py` to support `--language` / `hps.data.language`.
- **Kaggle notebook & docs**: Added `notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb` (24-stage workflow), `reports/kaggle_debugging_report.md`, `docs/AMHARIC_VITS_KAGGLE_EXECUTION_GUIDE.md`, and `docs/MULTILINGUAL_LANGUAGE_EXTENSION_GUIDE.md`.

# VITS Amharic TTS — Project Audit Report

**Repository**: `https://github.com/yeab-B/vits_for_tts.git`  
**Branch**: `main` (HEAD `71a44b7` + uncommitted working-tree changes)  
**Local Environment**: Python `3.14.10`, PyTorch `2.15.0+cu132`, Matplotlib `3.11.2`, GCC `16.2.1`, CPU-only (`torch.cuda.is_available() == False`)  
**Dataset**: `amharic_dataset/CAC_DA_TTS_am_augmented.csv` + `amharic_dataset/wav/`

---

## Executive Summary

The repository already contains a strong Amharic language plugin (`languages/amharic/`), dataset validation/preparation scripts (`scripts/validate_amharic_dataset.py`, `scripts/prepare_amharic_dataset.py`), fine-tuning initializer (`scripts/initialize_amharic_finetuning.py`), and an Amharic config (`configs/amharic_base.json`). However, the training entry point, Kaggle notebook, checkpoint resumption, and test coverage have **critical architectural and runtime defects** that prevent `train.py` from serving as the unified, verified single source of truth for both local and Kaggle execution.

---

## Detailed Audit Findings

### 1. Single Source of Truth Violation (`train.py` vs `train_ms.py` vs Kaggle Notebook)
- **File(s)**: `train.py`, `train_ms.py`, `notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb`
- **Function / Class**: `main()`, `run()`, `train_and_evaluate()`, `evaluate()`; Notebook Cells 14–19
- **Problem**:
  - `train.py` only supports single-speaker datasets (`TextAudioLoader`, `TextAudioCollate`, no `n_speakers`, no `sid`).
  - `train_ms.py` duplicates ~290 lines of `train.py` with 6 multi-speaker additions.
  - `configs/amharic_base.json` sets `"n_speakers": 165` (multi-speaker), so running `python train.py -c configs/amharic_base.json -m amharic_base` **crashes** when reading 3-column `wav|sid|text` manifests (`ValueError: too many values to unpack (expected 2)`).
  - The Kaggle notebook (`CELL 19`) calls `train_ms.py` instead of `train.py`, and `CELL 14–18` manually re-implement the training loop inline.
- **Root Cause**: No unified training module or `n_speakers`-aware dispatch in `train.py`.
- **Severity**: **CRITICAL**
- **Proposed Correction**:
  - Refactor `train.py` to support **both** single-speaker (`n_speakers <= 1`) and multi-speaker (`n_speakers > 1`) configurations cleanly, or extract shared training logic into a reusable module called by `train.py` (with `train_ms.py` delegating to `train.py` for backward compatibility).
  - Update `notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb` to invoke `train.py` for both smoke testing and full training.
- **Test Required**: `tests/training/test_training_smoke.py` executing `train.py` with `configs/amharic_base.json` (and an override `--max-steps 2`).

---

### 2. CPU / Single-Process Debugging Incompatibility in `train.py` & `train_ms.py`
- **File(s)**: `train.py`, `train_ms.py`
- **Function / Class**: `main()`, `run()`, `train_and_evaluate()`, `evaluate()`
- **Problem**:
  - Line 43: `assert torch.cuda.is_available(), "CPU training is not allowed."` hard-aborts on CPU.
  - `mp.spawn(run, nprocs=n_gpus, ...)` spawns 0 processes when `n_gpus == 0`.
  - `dist.init_process_group(backend='nccl', ...)` and `torch.cuda.set_device(rank)` fail without NVIDIA GPUs.
  - `.cuda(rank)` / `.cuda(0)` / `DDP(..., device_ids=[rank])` fail on CPU.
  - `GradScaler('cuda', enabled=hps.train.fp16_run)` and `autocast('cuda', enabled=hps.train.fp16_run)` fail or warn on CPU when `fp16_run` is `true` in `configs/amharic_base.json`.
  - `evaluate()` line 252 calls `generator.module.infer(...)`, which raises `AttributeError` when `generator` is not wrapped in `DDP`.
- **Root Cause**: Hardcoded CUDA/NCCL/DDP assumptions without safe device selection.
- **Severity**: **HIGH**
- **Proposed Correction**:
  - Preserve full Multi-GPU `DDP` + `nccl` + `fp16` on CUDA when `torch.cuda.is_available()` is `True`.
  - Add safe single-process CPU execution (`device = torch.device('cpu')`, `num_workers=0`, `pin_memory=False`, `use_fp16 = hps.train.fp16_run and use_cuda`, `gen_module = generator.module if hasattr(generator, 'module') else generator`).
- **Test Required**: `tests/training/test_training_smoke.py` running `train.py` on CPU; `tests/training/test_gpu_training.py` gated on `torch.cuda.is_available()`.

---

### 3. Checkpoint Resumption & Scheduler Bug (`ExponentialLR` + bare `except:`)
- **File(s)**: `train.py`, `train_ms.py`, `utils.py`
- **Function / Class**: `run()` (lines 105–115), `utils.latest_checkpoint_path()`
- **Problem**:
  - Bare `except:` on line 109 silently swallows corrupted checkpoints, shape mismatches, or permission errors instead of only catching missing checkpoints.
  - When resuming from `epoch_str >= 2`, `torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=hps.train.lr_decay, last_epoch=epoch_str-2)` raises `KeyError: "param 'initial_lr' is not specified in param_groups[0]"` because `optim_g` was freshly constructed without `'initial_lr'` in its `param_groups`.
  - `global_step = (epoch_str - 1) * len(train_loader)` discards mid-epoch step progress when checkpoints are saved every `eval_interval` steps (e.g. `G_1000.pth`).
- **Root Cause**: Legacy PyTorch 1.6 scheduler pattern and missing `initial_lr` / `global_step` tracking.
- **Severity**: **HIGH**
- **Proposed Correction**:
  - Catch `(FileNotFoundError, IndexError, AssertionError)` specifically when no checkpoint exists; re-raise unexpected errors.
  - Ensure `'initial_lr'` is populated in `param_groups` before passing `last_epoch >= 0` to `ExponentialLR`.
  - Persist and restore `global_step` cleanly (or parse step from checkpoint filename / metadata) without breaking existing `G_*.pth` / `D_*.pth` compatibility.
- **Test Required**: `tests/integration/test_checkpoint.py` testing save → load → resume across epochs (`epoch_str >= 2`) and verifying optimizer, scheduler, and `global_step` restoration.

---

### 4. `SynthesizerTrn` Single-Speaker (`n_speakers == 1`) Crash in `models.py`
- **File(s)**: `models.py`
- **Function / Class**: `SynthesizerTrn.__init__`, `SynthesizerTrn.forward`, `SynthesizerTrn.infer`
- **Problem**:
  - Line 456: `if n_speakers > 1: self.emb_g = nn.Embedding(n_speakers, gin_channels)`
  - Lines 462, 501: `if self.n_speakers > 0: g = self.emb_g(sid).unsqueeze(-1)`
  - If `n_speakers == 1`, `self.emb_g` is never created, causing `AttributeError: 'SynthesizerTrn' object has no attribute 'emb_g'`.
- **Root Cause**: Inconsistent condition (`> 1` vs `> 0`).
- **Severity**: **MEDIUM**
- **Proposed Correction**: Guard `forward` and `infer` with `if self.n_speakers > 1:` (matching `__init__`), and validate `sid is not None` when `n_speakers > 1`.
- **Test Required**: `tests/integration/test_model_forward.py` testing `n_speakers=0`, `n_speakers=1`, and `n_speakers=165`.

---

### 5. `configs/amharic_base.json` Path & CLI Mismatch
- **File(s)**: `configs/amharic_base.json`, `utils.py`
- **Function / Class**: `utils.get_hparams()`
- **Problem**:
  - `configs/amharic_base.json` points to `"prepared_amharic/train_filelist.txt"` and `"prepared_amharic/val_filelist.txt"`, which do not exist until `scripts/prepare_amharic_dataset.py` is run.
  - `utils.get_hparams()` requires `-m/--model` as a mandatory CLI argument and accepts `-c/--config`, `--language`, but lacks `--max-steps` / `--epochs` / `--batch-size` / `--training-files` / `--validation-files` overrides needed for reproducible smoke tests and Kaggle runs without mutating tracked config files.
  - `configs/amharic_base.json` has `"n_speakers": 165`, whereas `amharic_dataset/CAC_DA_TTS_am_augmented.csv` has 198 speakers in CSV and 165 speaker folders on disk (actual prepared `n_speakers` depends on valid speakers).
- **Root Cause**: Static config paths and rigid CLI argument parser.
- **Severity**: **MEDIUM**
- **Proposed Correction**:
  - Add a configuration validator (`validate_config` in `utils.py` or `configs/` helper) checking required fields, audio invariants (`hop_length == prod(upsample_rates)`), dataset file existence, and `n_speakers` consistency.
  - Support optional `--max-steps` and `--batch-size` overrides in `train.py` / `utils.get_hparams()` while still saving the resolved `config.json` snapshot to `logs/<model>/config.json`.
- **Test Required**: `tests/unit/test_config.py`.

---

### 6. `data_utils.py` Error Handling, Duplication & Text Length Filtering
- **File(s)**: `data_utils.py`
- **Function / Class**: `TextAudioLoader._filter()`, `TextAudioSpeakerLoader._filter()`, `get_audio()`, `get_text()`
- **Problem**:
  - `_filter()` calls `os.path.getsize(audiopath)` without checking `os.path.isfile(audiopath)`, producing an unhelpful OS error if a manifest entry is missing.
  - `_filter()` checks `len(text)` on the raw string before `add_blank` interspersing, and silently drops samples if all samples fall outside `[min_text_len, max_text_len]` or `DistributedBucketSampler` boundaries `[32, 300, ..., 1000]`.
  - `DistributedBucketSampler` discards samples shorter than `32` frames (`~0.51s` at 16 kHz) or longer than `1000` frames (`16.0s` at 16 kHz); if a small smoke-test subset has short files, `len(train_loader)` can become `0`!
  - `get_audio()` and `get_text()` are duplicated verbatim between `TextAudioLoader` and `TextAudioSpeakerLoader`.
- **Root Cause**: Inherited upstream VITS code without defensive checks.
- **Severity**: **MEDIUM**
- **Proposed Correction**:
  - Add clear `FileNotFoundError` / `ValueError` messages for missing audio files or empty filtered datasets.
  - Ensure `load_wav_to_torch` / `get_audio` validates finite values and non-empty waveforms.
- **Test Required**: `tests/integration/test_dataset_loader.py`, `tests/integration/test_dataloader.py`.

---

### 7. Missing Automated Test Suite (`tests/`)
- **File(s)**: `tests/` (does not exist)
- **Problem**: Zero automated unit, integration, training smoke, or inference tests exist in the repository.
- **Root Cause**: Project was developed ad-hoc with inline notebook checks.
- **Severity**: **HIGH**
- **Proposed Correction**: Create complete `tests/` suite (`unit/`, `integration/`, `training/`, `inference/`) runnable via `pytest` (and `unittest` fallback), covering normal cases, edge cases, invalid inputs, corrupted audio, unsupported characters, invalid configs, and incompatible checkpoints.
- **Test Required**: Full `tests/` suite execution.

---

### 8. `requirements.txt` Missing `pytest` and Version Verification
- **File(s)**: `requirements.txt`
- **Problem**: `pytest` is not listed in `requirements.txt` (and is not installed in the local Python environment).
- **Root Cause**: Test framework was never added.
- **Severity**: **LOW**
- **Proposed Correction**: Add `pytest>=7.0.0` to `requirements.txt` and ensure all tests also work with `python -m unittest` if `pytest` is absent.
- **Test Required**: `python -m pytest` / `python -m unittest`.

---

### 9. `monotonic_align/__init__.py` Missing Pure-Python Fallback / Absolute Import Safety
- **File(s)**: `monotonic_align/__init__.py`
- **Problem**: Currently tries `.core` then `.monotonic_align.core`. If `core.*.so` hasn't been built yet (or wrong Python ABI), `import monotonic_align` fails with `ModuleNotFoundError`.
- **Root Cause**: No fallback to `monotonic_align.core` or clear build error message.
- **Severity**: **LOW**
- **Proposed Correction**: Keep Cython `.core` as primary (verified working on Linux x86_64 CPython 3.14), and add a clear error or fallback if `core` is unbuilt.
- **Test Required**: `import monotonic_align` + `maximum_path` shape & monotonicity check.

---

## Audit Verification Matrix

| Area | Status in Audit | Action Needed |
|---|---|---|
| Git repo (`yeab-B/vits_for_tts`) | Present at `/home/eliora/projects/vits_for_tts` | Clean & commit verified fixes |
| Amharic dataset (`CAC_DA_TTS_am_augmented.csv` + `wav/`) | Present on disk (`38,439` rows, `27,916` readable WAVs) | Run `prepare_amharic_dataset.py` to generate manifests |
| `languages/amharic/` | Implemented & clean | Add unit tests for NFC, Ethiopic coverage, unknown chars |
| `train.py` | Single-speaker & CUDA-only | Unify single/multi-speaker + CPU/GPU + `--max-steps` + resume fix |
| `train_ms.py` | Duplicated code, CUDA-only | Delegate to `train.py` |
| `models.py` | `n_speakers == 1` bug | Fix `if self.n_speakers > 1:` |
| `utils.py` | Matplotlib fixed; `get_hparams` lacks validation/overrides | Add config validation & CLI overrides |
| `tests/` | Missing | Build full `tests/` suite |
| `notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb` | Calls `train_ms.py` & duplicates loop | Update to invoke `train.py` |

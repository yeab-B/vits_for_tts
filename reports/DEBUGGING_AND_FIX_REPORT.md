# Debugging and Fix Report

## 1. Failure Log & Root-Cause Resolutions

### Fix 1: Unified Single-Speaker & Multi-Speaker `train.py` (Single Source of Truth)
- **Failure / Defect**: `train.py` only supported single-speaker (`TextAudioLoader`), while `configs/amharic_base.json` uses `n_speakers: 165`. Running `train.py` on Amharic crashed with `ValueError: too many values to unpack (expected 2)`. `train_ms.py` duplicated the entire training loop.
- **Root Cause**: No `n_speakers`-aware dispatch in `train.py`.
- **Fix**: Unified `train.py` to select `TextAudioSpeakerLoader` / `TextAudioSpeakerCollate` when `n_speakers > 1` and `TextAudioLoader` / `TextAudioCollate` when `n_speakers <= 1`, passing `sid` to `SynthesizerTrn`. Updated `train_ms.py` to delegate directly to `train.main()`.
- **Verification**: `tests/training/test_training_smoke.py` (`PASS`).

### Fix 2: CPU & Single-Process Debugging Compatibility in `train.py`
- **Failure / Defect**: `assert torch.cuda.is_available(), "CPU training is not allowed."`, `nccl`, `.cuda()`, `DDP`, `GradScaler('cuda', enabled=True)`, and `generator.module.infer()` crashed on CPU machines.
- **Root Cause**: Hardcoded CUDA/DDP assumptions.
- **Fix**: Added safe device detection (`use_cuda = torch.cuda.is_available()`). Preserved `DDP` + `nccl` + `fp16` on CUDA GPUs, and added clean single-process CPU execution (`device = cpu`, `num_workers=0`, `use_fp16 = False`, `hasattr(generator, 'module')`).
- **Verification**: `tests/training/test_training_smoke.py` (`PASS`).

### Fix 3: Checkpoint Resumption `ExponentialLR` `KeyError: 'initial_lr'` & `global_step` Loss
- **Failure / Defect**: Resuming training at `epoch_str >= 2` raised `KeyError: "param 'initial_lr' is not specified in param_groups[0]"` in `ExponentialLR`. Bare `except:` swallowed real errors, and `global_step` was only approximated by epoch.
- **Root Cause**: Fresh optimizer `param_groups` lacked `initial_lr` when `last_epoch >= 0`, and `save_checkpoint` did not record `global_step`.
- **Fix**: Added `_build_scheduler()` in `train.py` to populate `initial_lr` on resume, narrowed exception handling to `(FileNotFoundError, IndexError, AssertionError)`, and added optional `global_step` persistence in `utils.save_checkpoint`.
- **Verification**: `tests/integration/test_checkpoint.py` and `tests/training/test_training_smoke.py` (`PASS`).

### Fix 4: `SynthesizerTrn` `n_speakers == 1` AttributeError
- **Failure / Defect**: `models.py` created `self.emb_g` only when `n_speakers > 1`, but `forward()` and `infer()` checked `if self.n_speakers > 0:`.
- **Root Cause**: Inconsistent speaker count threshold.
- **Fix**: Updated `forward()` and `infer()` in `models.py` to check `if self.n_speakers > 1:`.
- **Verification**: `tests/integration/test_model_forward.py::test_single_speaker_one` (`PASS`).

### Fix 5: `DistributedBucketSampler` `ZeroDivisionError` on Empty Bucket 0
- **Failure / Defect**: `DistributedBucketSampler._create_buckets()` popped empty buckets from index `len-1` down to `1`, skipping index `0`. If bucket `0` was empty, `__iter__` crashed with `ZeroDivisionError: integer division or modulo by zero`.
- **Root Cause**: Loop lower bound `0` (exclusive) instead of `-1`.
- **Fix**: Changed loop in `data_utils.py` to `range(len(buckets) - 1, -1, -1)` and added explicit empty-dataset/missing-file error messages.
- **Verification**: `tests/integration/test_dataset_loader.py` & `tests/training/test_training_smoke.py` (`PASS`).

### Fix 6: Optional Dependency Resilience (`soundfile`, `librosa`, `unidecode`, `tensorboard`)
- **Failure / Defect**: Running Amharic preparation, audio processing, or `train.py` in environments without `soundfile`, `librosa`, `unidecode`, or `tensorboard` raised `ModuleNotFoundError` even when those libraries were not needed for Amharic.
- **Root Cause**: Eager top-level imports.
- **Fix**:
  - `scripts/prepare_amharic_dataset.py`: Added `scipy.io.wavfile` fallback when `soundfile` is absent.
  - `text/__init__.py`: Lazy-imported `text.cleaners` only when English cleaners are invoked.
  - `mel_processing.py`: Added pure-NumPy Slaney Mel filterbank fallback when `librosa` is absent.
  - `train.py`: Added no-op `SummaryWriter` fallback when `tensorboard` is absent.
- **Verification**: All 23 local tests passed (`PASS`).

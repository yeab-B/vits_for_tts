# VITS Complete Technical Guide

## 1. Central Entry Point: `train.py`
`train.py` is the **Single Source of Truth** for both single-speaker and multi-speaker VITS training, locally and on Kaggle:
1. **Configuration (`utils.get_hparams`)**: Parses `-c/--config`, `-m/--model`, `-l/--language`, and optional overrides (`--max-steps`, `--epochs`, `--batch-size`, `--training-files`, `--validation-files`), validates invariants via `utils.validate_config()`, and snapshots `logs/<model>/config.json`.
2. **Device & Distributed Setup**: Uses `DDP` (`nccl`) and `GradScaler`/`autocast` FP16 on CUDA GPUs; cleanly falls back to single-process CPU execution (`num_workers=0`, `use_fp16=False`) for local debugging.
3. **Dataset & Bucketing (`data_utils.py`)**: Automatically selects `TextAudioSpeakerLoader` + `TextAudioSpeakerCollate` when `n_speakers > 1`, or `TextAudioLoader` + `TextAudioCollate` otherwise, paired with `DistributedBucketSampler`.
4. **Model & Losses (`models.py`, `losses.py`)**: Instantiates `SynthesizerTrn` (TextEncoder, PosteriorEncoder, ResidualCouplingBlock, StochasticDurationPredictor, HiFi-GAN Generator) and `MultiPeriodDiscriminator`. Optimizes LS-GAN adversarial loss, feature matching loss, L1 mel loss (`c_mel=45`), KL divergence (`c_kl=1.0`), and duration loss.
5. **Checkpointing & Resumption (`utils.py`)**: Saves `G_<step>.pth` and `D_<step>.pth` with model weights, optimizer state, epoch, learning rate, and `global_step`, and restores `ExponentialLR` cleanly via `_build_scheduler()`.

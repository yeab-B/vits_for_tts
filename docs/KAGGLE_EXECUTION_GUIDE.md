# Kaggle Execution Guide (`notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb`)

The Kaggle notebook executes the **exact same `train.py` codebase** as local runs:
1. Clones `https://github.com/yeab-B/vits_for_tts.git` (`main`).
2. Verifies CUDA GPU availability (`assert torch.cuda.is_available()`).
3. Installs dependencies (`requirements.txt` + `espeak-ng`) and builds `monotonic_align`.
4. Discovers `CAC_DA_TTS_am_augmented.csv` under `/kaggle/input/`, validates audio/text, and runs `scripts/prepare_amharic_dataset.py --update-config configs/amharic_base.json`.
5. Runs `pytest tests -v` and a 3-step GPU smoke test through `train.py --max-steps 3`.
6. Launches full training via `!python train.py -c configs/amharic_base.json -m amharic_base --language am`.
7. Validates saved checkpoints (`G_*.pth`, `D_*.pth`) and synthesizes Amharic WAV samples.

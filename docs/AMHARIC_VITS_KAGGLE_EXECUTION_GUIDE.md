# Amharic VITS Kaggle Execution Guide

1. **GitHub Repository Setup**: Ensure your latest changes are pushed to `https://github.com/yeab-B/vits_for_tts.git` (`main` branch). If private, add a Kaggle Secret named `GITHUB_TOKEN`.
2. **Kaggle GPU Activation**: In Kaggle Notebook Settings, set **Accelerator → GPU (T4 or P100)** and **Internet → On**.
3. **Dataset Attachment**: Attach your Amharic dataset (`CAC_DA_TTS_am_augmented.csv` + `wav/` directory) as a Kaggle Input dataset.
4. **Notebook Execution**: Upload/open `notebooks/Amharic_VITS_Kaggle_GPU_Training.ipynb` and run **CELL 1** through **CELL 24** in order.
5. **Dependency Installation**: **CELL 5** installs `espeak-ng` and `requirements.txt` while keeping Kaggle's preinstalled CUDA PyTorch.
6. **Dataset Validation**: **CELL 9** runs `scripts/validate_amharic_dataset.py` and saves `reports/amharic_dataset_validation.json`.
7. **Amharic Configuration**: **CELL 10** & **CELL 12** generate `prepared_amharic/` manifests and update `configs/amharic_base.json` (`16000 Hz`, `n_speakers`, `language: "am"`).
8. **Checkpoint Initialization**: **CELL 13** runs `scripts/initialize_amharic_finetuning.py` (`auto` mode: resumes `logs/amharic_base/` if checkpoints exist, adapts `PRETRAINED_G` if provided, or starts from scratch).
9. **Training**: **CELL 19** launches `python train_ms.py -c configs/amharic_base.json -m amharic_base --language am`.
10. **Resuming Training**: Re-run **CELL 1–13** and **CELL 19** with the existing `logs/amharic_base/G_*.pth` and `D_*.pth` checkpoints; `train_ms.py` automatically resumes from the latest checkpoint.
11. **Speech Generation**: **CELL 22–23** synthesize 5 Amharic test sentences into `/kaggle/working/amharic_outputs/` and play them back.
12. **Output Retrieval**: Download `/kaggle/working/vits_for_tts/logs/amharic_base/` and `/kaggle/working/amharic_outputs/` from the Kaggle Output panel or save as a Kaggle Dataset version.
13. **Troubleshooting**: If CUDA OOM occurs, lower `train.batch_size` (e.g., `16` → `8`) in `configs/amharic_base.json`.

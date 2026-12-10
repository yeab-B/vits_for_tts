import shutil
import subprocess
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]


class TestGPUTraining(unittest.TestCase):
    def test_cuda_training_smoke(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU is not available in this local environment")

        val_manifest = ROOT / "prepared_amharic" / "val_filelist.txt"
        if not val_manifest.is_file():
            self.skipTest("prepared_amharic/val_filelist.txt not generated yet")

        model_name = "_smoke_test_amharic_gpu"
        log_dir = ROOT / "logs" / model_name
        if log_dir.exists():
            shutil.rmtree(log_dir)

        try:
            cmd = [
                sys.executable, "train.py",
                "-c", "configs/amharic_base.json",
                "-m", model_name,
                "--language", "am",
                "--batch-size", "2",
                "--training-files", str(val_manifest),
                "--validation-files", str(val_manifest),
                "--max-steps", "2",
            ]
            subprocess.run(cmd, cwd=str(ROOT), check=True)
            self.assertTrue((log_dir / "G_2.pth").is_file())
        finally:
            if log_dir.exists():
                shutil.rmtree(log_dir)


if __name__ == "__main__":
    unittest.main()

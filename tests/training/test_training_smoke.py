import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestTrainingSmoke(unittest.TestCase):
    def test_train_py_smoke_two_steps_and_resume(self):
        val_manifest = ROOT / "prepared_amharic" / "val_filelist.txt"
        if not val_manifest.is_file():
            self.skipTest("prepared_amharic/val_filelist.txt not generated yet")

        model_name = "_smoke_test_amharic"
        log_dir = ROOT / "logs" / model_name
        if log_dir.exists():
            shutil.rmtree(log_dir)

        try:
            # First run: 1 step, saves G_1.pth and D_1.pth
            cmd1 = [
                sys.executable, "train.py",
                "-c", "configs/amharic_base.json",
                "-m", model_name,
                "--language", "am",
                "--batch-size", "2",
                "--training-files", str(val_manifest),
                "--validation-files", str(val_manifest),
                "--max-steps", "1",
            ]
            res1 = subprocess.run(cmd1, cwd=str(ROOT), capture_output=True, text=True, check=True)
            self.assertTrue((log_dir / "config.json").is_file())
            self.assertTrue((log_dir / "G_1.pth").is_file(), msg=res1.stdout + res1.stderr)
            self.assertTrue((log_dir / "D_1.pth").is_file(), msg=res1.stdout + res1.stderr)

            # Second run: resume from G_1.pth / D_1.pth up to step 2
            cmd2 = [
                sys.executable, "train.py",
                "-c", "configs/amharic_base.json",
                "-m", model_name,
                "--language", "am",
                "--batch-size", "2",
                "--training-files", str(val_manifest),
                "--validation-files", str(val_manifest),
                "--max-steps", "2",
            ]
            res2 = subprocess.run(cmd2, cwd=str(ROOT), capture_output=True, text=True, check=True)
            self.assertTrue((log_dir / "G_2.pth").is_file(), msg=res2.stdout + res2.stderr)
            self.assertTrue((log_dir / "D_2.pth").is_file(), msg=res2.stdout + res2.stderr)
        finally:
            if log_dir.exists():
                shutil.rmtree(log_dir)


if __name__ == "__main__":
    unittest.main()

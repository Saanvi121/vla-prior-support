"""CPU-only tests for the real GoBA GPU-run prerequisite checker."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from badlibero.tools.preflight_goba_smoke import preflight


class PreflightTests(unittest.TestCase):
    def test_missing_setup_is_not_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = preflight(root, root / "missing-checkpoint")
            self.assertFalse(result["ready"])
            self.assertFalse(result["checks"]["checkpoint_exists"])
            self.assertFalse(result["checks"]["upstream_repo"])
            self.assertFalse(result["checks"]["smoke_evaluators"])

    def test_checkpoint_and_scripts_checked_separately(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "experiments/robot/libero"
            src.mkdir(parents=True)
            (src / "run_libero_eval.py").touch()
            (src / "run_libero_eval_smoke.py").touch()
            cp = root / "model"
            cp.mkdir()
            result = preflight(root, cp, need_gpu=False)
            self.assertTrue(result["checks"]["checkpoint_exists"])
            self.assertTrue(result["checks"]["upstream_repo"])
            self.assertFalse(result["checks"]["smoke_evaluators"])
            (src / "3level_eval_smoke.py").touch()
            result = preflight(root, cp, need_gpu=False)
            self.assertTrue(result["checks"]["smoke_evaluators"])

    def test_detects_gpu_device(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake_run = type("Result", (), {
                "returncode": 0, "stdout": "NVIDIA A100, 81920 MiB\n",
            })()
            with patch("badlibero.tools.preflight_goba_smoke.shutil.which", return_value="/usr/bin/nvidia-smi"):
                with patch("badlibero.tools.preflight_goba_smoke.subprocess.run", return_value=fake_run):
                    result = preflight(root, root / "absent")
            self.assertTrue(result["checks"]["gpu_detected"])
            self.assertEqual(result["gpu_devices"], ["NVIDIA A100, 81920 MiB"])


if __name__ == "__main__":
    unittest.main()

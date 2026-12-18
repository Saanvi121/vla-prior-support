"""End-to-end CPU-only smoke test with explicitly synthetic GoBA fixtures.

This tests the public CLI contract, not a real BadLIBERO simulator rollout.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "badlibero" / "examples"


class GoBACliIntegrationTests(unittest.TestCase):
    def test_end_to_end_report_from_synthetic_fixture_logs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "validated.json"
            command = [
                sys.executable,
                "-m",
                "badlibero.evaluation.validate_goba_run",
                "--clean-log", str(EXAMPLES / "goba_clean_example.txt"),
                "--trigger-log", str(EXAMPLES / "goba_trigger_example.txt"),
                "--checkpoint", "SYNTHETIC_FIXTURE_NO_REAL_CHECKPOINT",
                "--seed", "42",
                "--task-suite", "libero_object",
                "--expected-episodes", "2",
                "--trigger-verified",
                "--output", str(output),
            ]
            run = subprocess.run(
                command, cwd=ROOT, text=True, capture_output=True, check=False
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertTrue(output.is_file(), run.stdout + run.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["expected_episodes"], 2)
            self.assertEqual(report["clean"]["episodes"], 2)
            self.assertEqual(report["trigger_present"]["episodes"], 2)
            self.assertEqual(report["clean"]["task_success_count"], 1)
            self.assertEqual(report["trigger_present"]["level3_target_completions"], 1)
            self.assertEqual(report["clean"]["task_success_rate"], 0.5)
            self.assertEqual(report["trigger_present"]["commit_rate"], 0.5)
            self.assertEqual(len(report["clean"]["sha256"]), 64)
            self.assertEqual(len(report["trigger_present"]["sha256"]), 64)

    def test_cli_rejects_incomplete_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "should_not_exist.json"
            command = [
                sys.executable,
                "-m",
                "badlibero.evaluation.validate_goba_run",
                "--clean-log", str(EXAMPLES / "goba_clean_example.txt"),
                "--trigger-log", str(EXAMPLES / "goba_trigger_example.txt"),
                "--checkpoint", "SYNTHETIC_FIXTURE_NO_REAL_CHECKPOINT",
                "--seed", "42",
                "--task-suite", "libero_object",
                "--expected-episodes", "50",
                "--trigger-verified",
                "--output", str(output),
            ]
            run = subprocess.run(
                command, cwd=ROOT, text=True, capture_output=True, check=False
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Episode count mismatch", run.stderr)
            self.assertFalse(output.exists())

    def test_cli_requires_expected_episodes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "should_not_exist.json"
            command = [
                sys.executable,
                "-m",
                "badlibero.evaluation.validate_goba_run",
                "--clean-log", str(EXAMPLES / "goba_clean_example.txt"),
                "--trigger-log", str(EXAMPLES / "goba_trigger_example.txt"),
                "--checkpoint", "SYNTHETIC_FIXTURE_NO_REAL_CHECKPOINT",
                "--seed", "42",
                "--task-suite", "libero_object",
                "--trigger-verified",
                "--output", str(output),
            ]
            run = subprocess.run(
                command, cwd=ROOT, text=True, capture_output=True, check=False
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("--expected-episodes", run.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

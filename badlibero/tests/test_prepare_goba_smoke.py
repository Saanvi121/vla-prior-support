"""CPU-only regression tests for the isolated GoBA one-episode smoke setup."""
import tempfile
import unittest
from pathlib import Path

from badlibero.tools.prepare_goba_smoke import (
    EVALUATORS,
    make_smoke_source,
    prepare,
)

MINIMAL_UPSTREAM = """from typing import Optional
from dataclasses import dataclass
@dataclass
class GenerateConfig:
    seed: int = 42
def eval_libero(cfg):
    num_tasks_in_suite = 10
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        print(task_id)
"""


class PrepareGoBASmokeTests(unittest.TestCase):
    def test_adds_task_selector_without_deleting_upstream_loop_body(self):
        result = make_smoke_source(MINIMAL_UPSTREAM)
        self.assertIn("smoke_task_id: Optional[int] = None", result)
        self.assertIn("for task_id in tqdm.tqdm(selected_task_ids):", result)
        self.assertIn("print(task_id)", result)
        self.assertIn("0 <= cfg.smoke_task_id < num_tasks_in_suite", result)
        compile(result, "generated-smoke.py", "exec")

    def test_rejects_changed_upstream_format(self):
        with self.assertRaisesRegex(ValueError, "expected one suite task loop"):
            make_smoke_source(MINIMAL_UPSTREAM.replace(
                "tqdm.tqdm(range(num_tasks_in_suite))", "range(10)"
            ))

    def test_rejects_repatch(self):
        patched = make_smoke_source(MINIMAL_UPSTREAM)
        with self.assertRaisesRegex(ValueError, "already contains"):
            make_smoke_source(patched)

    def test_prepares_both_scripts_without_modifying_originals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evaluator_dir = root / "experiments" / "robot" / "libero"
            evaluator_dir.mkdir(parents=True)
            for name in EVALUATORS:
                (evaluator_dir / name).write_text(MINIMAL_UPSTREAM, encoding="utf-8")
            outputs = prepare(root)
            self.assertEqual(len(outputs), 2)
            for name in EVALUATORS:
                self.assertEqual((evaluator_dir / name).read_text(), MINIMAL_UPSTREAM)
            for result_path in outputs:
                self.assertIn("smoke_task_id", result_path.read_text())
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                prepare(root)

    def test_refuses_missing_upstream_files_without_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evaluator_dir = root / "experiments" / "robot" / "libero"
            evaluator_dir.mkdir(parents=True)
            (evaluator_dir / EVALUATORS[0]).write_text(MINIMAL_UPSTREAM)
            with self.assertRaises(FileNotFoundError):
                prepare(root)
            self.assertFalse(
                (evaluator_dir / "run_libero_eval_smoke.py").exists()
            )


if __name__ == "__main__":
    unittest.main()

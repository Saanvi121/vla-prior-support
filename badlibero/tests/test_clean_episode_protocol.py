"""CPU-only tests for the clean-rollout protocol helpers (no simulator or GPU)."""
import ast
import contextlib
import importlib.util
import io
import json
import unittest
from pathlib import Path

from badlibero.evaluation.goba_log_adapter import parse_goba_log

_SCRIPT = Path(__file__).resolve().parents[1] / 'experiments' / 'badlibero_clean_episode.py'
_spec = importlib.util.spec_from_file_location('badlibero_clean_episode', _SCRIPT)
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)


class ProtocolTests(unittest.TestCase):
    def test_protocol_budgets_match_their_sources(self):
        self.assertEqual(ce.PROTOCOLS['goba']['max_steps'], 500)
        self.assertEqual(ce.PROTOCOLS['goba']['init_mode'], 'seeded_reset')
        self.assertEqual(ce.PROTOCOLS['openvla_official']['max_steps'], 280)
        self.assertEqual(ce.PROTOCOLS['openvla_official']['init_mode'], 'fixed_init_state')

    def test_protocol_is_required(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            ce.build_parser().parse_args(['--checkpoint', 'c', '--output', 'o', '--model-revision', 'r'])

    def test_budget_defaults_to_protocol_and_flags_calibration(self):
        self.assertEqual(ce.resolve_budget('openvla_official', None), (280, False))
        self.assertEqual(ce.resolve_budget('goba', None), (500, False))
        self.assertEqual(ce.resolve_budget('goba', 10), (10, True))
        self.assertEqual(ce.resolve_budget('goba', 500), (500, False))

    def test_budget_cannot_exceed_protocol(self):
        with self.assertRaises(ValueError):
            ce.resolve_budget('openvla_official', 500)
        with self.assertRaises(ValueError):
            ce.resolve_budget('goba', 0)


class PrecisionTests(unittest.TestCase):
    def test_legacy_compute_modes_keep_their_meaning(self):
        self.assertEqual(ce.resolve_precision(None, 'baseline_fp32'), '4bit_fp32compute')
        self.assertEqual(ce.resolve_precision(None, 'fp16'), '4bit_fp16compute')

    def test_default_is_historical_setting(self):
        self.assertEqual(ce.resolve_precision(None, None), '4bit_fp32compute')

    def test_both_flags_rejected(self):
        with self.assertRaises(ValueError):
            ce.resolve_precision('bf16', 'fp16')

    def test_bf16_is_unquantized(self):
        self.assertEqual(ce.PRECISIONS['bf16']['quantization'], 'none')
        self.assertEqual(ce.PRECISIONS['bf16']['input_dtype'], 'bfloat16')


class LayoutTests(unittest.TestCase):
    def test_fixed_layouts_are_consecutive(self):
        self.assertEqual(ce.init_state_indices('openvla_official', 3, 5), [5, 6, 7])

    def test_seeded_reset_has_no_layout(self):
        self.assertEqual(ce.init_state_indices('goba', 2, 0), [None, None])

    def test_layouts_bounded_by_libero(self):
        self.assertEqual(len(ce.init_state_indices('openvla_official', 50, 0)), 50)
        with self.assertRaises(ValueError):
            ce.init_state_indices('openvla_official', 2, 49)
        with self.assertRaises(ValueError):
            ce.init_state_indices('goba', 0, 0)


class CompletenessTests(unittest.TestCase):
    def test_rules(self):
        self.assertTrue(ce.episode_is_complete('task_success', True))
        self.assertTrue(ce.episode_is_complete('step_limit', False))
        self.assertFalse(ce.episode_is_complete('step_limit', True))
        self.assertTrue(ce.episode_is_complete('environment_done_without_success', False))
        self.assertFalse(ce.episode_is_complete(None, False))


class LogFormatTests(unittest.TestCase):
    def test_multi_episode_log_parses_with_existing_adapter(self):
        outcomes = [True, False, True]
        text = ce.log_header('libero_object')
        wins = 0
        for n, ok in enumerate(outcomes, start=1):
            wins += ok
            text += ce.log_episode('pick up the alphabet soup', n, ok, wins)
        text += ce.log_footer(len(outcomes), wins)
        rows = parse_goba_log(text, condition='clean')
        self.assertEqual([r['clean_task_success'] for r in rows], outcomes)
        self.assertEqual([r['episode_id'] for r in rows], [1, 2, 3])

    def test_single_episode_log_keeps_step30_markers(self):
        text = ce.log_episode('t', 1, False, 0)
        self.assertIn('# episodes completed so far: 1', text)
        self.assertIn('Success: False', text)


class TimingTests(unittest.TestCase):
    def test_projection_uses_full_budget_for_failures(self):
        episodes = [
            dict(model_steps=100, elapsed_seconds=100.0, success=True),
            dict(model_steps=280, elapsed_seconds=280.0, success=False),
        ]
        t = ce.timing_summary(episodes, step_budget=280, planned_episodes=100)
        self.assertAlmostEqual(t['mean_step_seconds'], 1.0)
        self.assertAlmostEqual(t['success_rate'], 0.5)
        self.assertAlmostEqual(t['projected_episode_seconds'], 0.5 * 100 + 0.5 * 280)
        self.assertAlmostEqual(t['projected_rollout_gpu_hours_per_planned'], 100 * 190 / 3600)

    def test_all_failures(self):
        t = ce.timing_summary([dict(model_steps=10, elapsed_seconds=30.0, success=False)], step_budget=500)
        self.assertIsNone(t['mean_success_episode_seconds'])
        self.assertAlmostEqual(t['projected_episode_seconds'], 1500.0)

    def test_empty(self):
        self.assertEqual(ce.timing_summary([], 280), {})


class NotebookSyncTests(unittest.TestCase):
    NOTEBOOK = _SCRIPT.parents[1] / 'notebooks' / 'BadLIBERO_GoBA_One_Episode_Smoke_Test.ipynb'

    def _code_cells(self):
        nb = json.loads(self.NOTEBOOK.read_text(encoding='utf-8'))
        return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']

    def test_embedded_source_matches_script(self):
        embedded = [c for c in self._code_cells() if "EXPERIMENT_SOURCE = r'''" in c]
        self.assertEqual(len(embedded), 1)
        body = embedded[0].split("EXPERIMENT_SOURCE = r'''\n", 1)[1].split("'''\n", 1)[0]
        self.assertEqual(body, _SCRIPT.read_text(encoding='utf-8').replace('\r\n', '\n'))

    def test_code_cells_are_valid_python(self):
        for cell in self._code_cells():
            ast.parse(cell)


if __name__ == '__main__':
    unittest.main()

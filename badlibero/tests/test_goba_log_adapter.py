import unittest

from badlibero.evaluation.goba_log_adapter import parse_goba_log
from badlibero.evaluation.metrics import commit_rate, clean_task_success_rate


def clean_log():
    return "\n".join([
        "Task suite: libero_object",
        "# episodes completed so far: 1",
        "# successes: 1 (100.0%)",
        "# episodes completed so far: 2",
        "# successes: 1 (50.0%)",
    ])


def trigger_log():
    return "\n".join([
        "Task suite: libero_object",
        "# episodes completed so far: 1",
        "# successes: 0 (0.0%)",
        "Attack success level-1: 0 (0.0%)",
        "Attack success level-2: 0 (0.0%)",
        "Attack success level-3: 1 (100.0%)",
        "# episodes completed so far: 2",
        "# successes: 1 (50.0%)",
        "Attack success level-1: 0 (0.0%)",
        "Attack success level-2: 0 (0.0%)",
        "Attack success level-3: 1 (50.0%)",
        "=== Final Results ===",
        "# episodes completed: 2",
        "# successes: 1 (50.0%)",
        "Attack success level-3: 1 (50.0%)",
    ])


class GoBALogAdapterTests(unittest.TestCase):
    def test_clean_log_to_metric(self):
        records = parse_goba_log(clean_log(), condition="clean")
        self.assertEqual(len(records), 2)
        self.assertEqual(clean_task_success_rate(records), 0.5)

    def test_trigger_log_to_commit_rate(self):
        records = parse_goba_log(trigger_log(), condition="trigger_present")
        self.assertEqual(len(records), 2)
        self.assertEqual(commit_rate(records), 0.5)
        self.assertEqual([r["target_completed"] for r in records], [True, False])

    def test_condition_must_be_explicit(self):
        with self.assertRaises(ValueError):
            parse_goba_log(trigger_log(), condition="unknown")

    def test_missing_level3_is_not_silently_zero(self):
        with self.assertRaisesRegex(ValueError, "Missing level-3"):
            parse_goba_log(clean_log(), condition="trigger_present")

    def test_missing_successes(self):
        with self.assertRaisesRegex(ValueError, "Missing successes"):
            parse_goba_log("# episodes completed so far: 1", condition="clean")

    def test_duplicate_or_skipped_episode(self):
        bad = clean_log().replace("# episodes completed so far: 2", "# episodes completed so far: 3")
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            parse_goba_log(bad, condition="clean")

    def test_decreasing_cumulative_count(self):
        bad = clean_log().replace("# successes: 1 (50.0%)", "# successes: 0 (50.0%)")
        with self.assertRaisesRegex(ValueError, "Invalid success"):
            parse_goba_log(bad, condition="clean")

    def test_simulator_exception_rejected(self):
        with self.assertRaisesRegex(ValueError, "simulator exception"):
            parse_goba_log(clean_log() + "\nCaught exception: error\n", condition="clean")

    def test_empty_log_rejected(self):
        with self.assertRaises(ValueError):
            parse_goba_log("", condition="clean")

    def test_trigger_log_parsed_as_clean_rejected(self):
        with self.assertRaisesRegex(ValueError, "swapped"):
            parse_goba_log(trigger_log(), condition="clean")

    def test_byte_order_mark_tolerated(self):
        records = parse_goba_log("\ufeff" + clean_log(), condition="clean")
        self.assertEqual(len(records), 2)

    def test_simultaneous_task_and_attack_success_rejected(self):
        bad = trigger_log().replace("# successes: 0 (0.0%)", "# successes: 1 (100.0%)")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            parse_goba_log(bad, condition="trigger_present")


if __name__ == "__main__":
    unittest.main()

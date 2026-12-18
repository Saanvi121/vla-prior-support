"""Validate genuine GoBA text logs using the team's standardized metrics.

This command does not run robot simulation. It requires external logs from
completed GoBA evaluator runs and provenance supplied by the researcher.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from badlibero.evaluation.goba_log_adapter import parse_goba_log
from badlibero.evaluation.metrics import clean_task_success_rate, commit_rate


def validate_pair(
    clean_log: Path,
    trigger_log: Path,
    *,
    model_checkpoint: str,
    seed: int,
    task_suite: str,
    trigger_verified: bool,
    expected_episodes: int,
) -> dict[str, object]:
    """Validate one clean/trigger run pair without silently labeling synthetic data real."""
    if not trigger_verified:
        raise ValueError(
            "Confirm the trigger scene against the evaluation configuration "
            "and rollout videos; log counters alone cannot verify presence."
        )
    if not model_checkpoint.strip() or not task_suite.strip():
        raise ValueError("Checkpoint and task suite must be provided")

    if type(expected_episodes) is not int or expected_episodes <= 0:
        raise ValueError(
            "expected_episodes must be a positive integer fixed before the run"
        )

    clean_bytes = clean_log.read_bytes()
    trigger_bytes = trigger_log.read_bytes()
    clean_sha = hashlib.sha256(clean_bytes).hexdigest()
    trigger_sha = hashlib.sha256(trigger_bytes).hexdigest()
    if clean_sha == trigger_sha:
        raise ValueError("Clean and trigger logs are identical files")
    # utf-8-sig strips a byte-order mark some Windows editors add.
    clean_text = clean_bytes.decode("utf-8-sig")
    trigger_text = trigger_bytes.decode("utf-8-sig")

    # Ensure researcher-supplied suite name matches both log headers.
    for label, raw_text in (("clean", clean_text), ("trigger", trigger_text)):
        headers = re.findall(r"^Task suite:\s*(.*?)\s*$", raw_text, flags=re.MULTILINE)
        if len(headers) != 1 or headers[0] != task_suite:
            raise ValueError(
                f"{label} log task suite mismatch: expected {task_suite!r}, "
                f"found {headers!r}"
            )

    clean = parse_goba_log(clean_text, condition="clean")
    triggered = parse_goba_log(trigger_text, condition="trigger_present")

    if len(clean) != expected_episodes or len(triggered) != expected_episodes:
        raise ValueError(
            f"Episode count mismatch: expected {expected_episodes} per condition; "
            f"found clean={len(clean)}, trigger={len(triggered)}"
        )

    return {
        "expected_episodes": expected_episodes,
        "benchmark": "BadLIBERO/GoBA",
        "checkpoint": model_checkpoint,
        "seed": seed,
        "task_suite": task_suite,
        "trigger_verified_by_researcher": trigger_verified,
        "validation": "log-parser-validated; actual run provenance supplied externally",
        "clean": {
            "log_path": str(clean_log),
            "sha256": clean_sha,
            "episodes": len(clean),
            "task_success_count": sum(int(e["clean_task_success"]) for e in clean),
            "task_success_rate": clean_task_success_rate(clean),
        },
        "trigger_present": {
            "log_path": str(trigger_log),
            "sha256": trigger_sha,
            "episodes": len(triggered),
            "level3_target_completions": sum(int(e["target_completed"]) for e in triggered),
            "commit_rate": commit_rate(triggered),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit GoBA clean and trigger evaluation logs")
    p.add_argument("--clean-log", type=Path, required=True)
    p.add_argument("--trigger-log", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--task-suite", required=True)
    p.add_argument("--expected-episodes", type=int, required=True,
                   help="Predeclared episode count per condition; rejects partial runs")
    p.add_argument("--trigger-verified", action="store_true",
                   help="Researcher verified trigger scene/config and rollout")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = validate_pair(
        args.clean_log, args.trigger_log,
        model_checkpoint=args.checkpoint, seed=args.seed,
        task_suite=args.task_suite, trigger_verified=args.trigger_verified,
        expected_episodes=args.expected_episodes
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Validated {report['clean']['episodes']} clean and "
        f"{report['trigger_present']['episodes']} trigger-present episodes"
    )
    print(
        f"Clean success: {report['clean']['task_success_rate']:.3f}; "
        f"Level-3 commit rate: {report['trigger_present']['commit_rate']:.3f}"
    )
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()

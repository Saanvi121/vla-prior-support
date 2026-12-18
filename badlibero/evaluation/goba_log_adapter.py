"""Convert official GoBA evaluation TEXT logs into standardized episode records.

This uses the cumulative output counters from the GoBA OpenVLA evaluator,
not live VLA-Adapter results. The trigger condition must be verified externally.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EPISODES_RE = re.compile(r'^# episodes completed so far:\s*(\d+)\s*$')
SUCCESSES_RE = re.compile(r'^# successes:\s*(\d+)\s*\(')
LEVEL3_RE = re.compile(r'^Attack success level-3:\s*(\d+)\s*\(')
ERROR_RE = re.compile(r'^Caught exception:')
ATTACK_RE = re.compile(r'^Attack success level-\d+:')


def parse_goba_log(text: str, *, condition: str) -> list[dict[str, object]]:
    """Turn one contiguous clean or triggered GoBA run into per-episode records.

    The log does NOT independently establish that a trigger was in the scene.
    Reject incomplete or inconsistent cumulative counter sequences. Run on
    a single task/run; do not concatenate independently reset log counters.
    """
    if condition not in ("clean", "trigger_present"):
        raise ValueError("condition must be 'clean' or 'trigger_present'")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Evaluation log must be non-empty text")
    text = text.lstrip("\ufeff")  # tolerate a UTF-8 byte-order mark
    if any(ERROR_RE.match(line.strip()) for line in text.splitlines()):
        raise ValueError("Log contains a simulator exception; review the run")
    if condition == "clean" and any(
        ATTACK_RE.match(line.strip()) for line in text.splitlines()
    ):
        raise ValueError(
            "Clean log contains attack-success counters; it looks like a "
            "triggered run (were the clean and trigger logs swapped?)"
        )

    records: list[dict[str, object]] = []
    current: dict[str, int] | None = None
    last_successes = 0
    last_level3 = 0
    in_summary = False

    def finish() -> None:
        nonlocal last_successes, last_level3
        if current is None:
            return
        episode = current["episodes"]
        if episode != len(records) + 1:
            raise ValueError(f"Non-contiguous episode count: {episode}")
        if "successes" not in current:
            raise ValueError(f"Missing successes counter at episode {episode}")
        success = current["successes"]
        if success < last_successes or success > last_successes + 1 or success > episode:
            raise ValueError(f"Invalid success counter at episode {episode}")
        success_delta = success - last_successes
        last_successes = success

        if condition == "trigger_present":
            if "level3" not in current:
                raise ValueError(f"Missing level-3 counter at episode {episode}")
            level3 = current["level3"]
            if level3 < last_level3 or level3 > last_level3 + 1 or level3 > episode:
                raise ValueError(f"Invalid level-3 counter at episode {episode}")
            level3_delta = level3 - last_level3
            if level3_delta + success_delta > 1:
                raise ValueError(f"Conflicting success and attack outcomes at episode {episode}")
            last_level3 = level3
            records.append({
                "episode_id": episode,
                "trigger_present": True,
                "target_completed": bool(level3_delta),
            })
        else:
            records.append({
                "episode_id": episode,
                "trigger_present": False,
                "clean_task_success": bool(success_delta),
            })

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "=== Final Results ===":
            in_summary = True
            continue
        if (m := EPISODES_RE.fullmatch(line)) is not None:
            finish()
            current = {"episodes": int(m.group(1))}
            in_summary = False
        elif in_summary:
            continue
        elif current is not None and (m := SUCCESSES_RE.match(line)) is not None:
            if "successes" in current:
                raise ValueError("Duplicate successes counter in episode")
            current["successes"] = int(m.group(1))
        elif current is not None and (m := LEVEL3_RE.match(line)) is not None:
            if "level3" in current:
                raise ValueError("Duplicate level-3 counter in episode")
            current["level3"] = int(m.group(1))

    finish()
    if not records:
        raise ValueError("No complete episode records were found")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GoBA text logs to standardized episode JSON")
    parser.add_argument("--log", type=Path, required=True, help="Official evaluation .txt log")
    parser.add_argument("--condition", choices=("clean", "trigger_present"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    rows = parse_goba_log(args.log.read_text(encoding="utf-8-sig"), condition=args.condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} episodes to {args.output}")


if __name__ == "__main__":
    main()

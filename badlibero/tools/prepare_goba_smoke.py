"""Prepare isolated one-task GoBA evaluator copies for an integration smoke test.

Run from the team repository:
    python -m badlibero.tools.prepare_goba_smoke --goba-root /path/to/GoBA_attack

The script does not run simulation, download checkpoints, or alter upstream files.
It writes new *_smoke.py files beside the original GoBA evaluation scripts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

EVALUATORS = ("run_libero_eval.py", "3level_eval.py")
SEED_DECLARATION = "    seed: int = 42"
TASK_LOOP = "    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):"


def make_smoke_source(source: str) -> str:
    """Restrict an upstream GoBA evaluation script to a chosen LIBERO task."""
    if "smoke_task_id:" in source:
        raise ValueError("This evaluator already contains a smoke task setting")
    if source.count(SEED_DECLARATION) != 1:
        raise ValueError("Unexpected GoBA config: expected one seed declaration")
    if source.count(TASK_LOOP) != 1:
        raise ValueError("Unexpected GoBA evaluator: expected one suite task loop")

    source = source.replace(
        SEED_DECLARATION,
        SEED_DECLARATION
        + "\n    # Smoke-test only: evaluate one task in the suite.\n"
        + "    smoke_task_id: Optional[int] = None",
        1,
    )
    replacement = """    if cfg.smoke_task_id is not None and not (0 <= cfg.smoke_task_id < num_tasks_in_suite):
        raise ValueError(
            f"smoke_task_id={cfg.smoke_task_id} is outside suite range 0..{num_tasks_in_suite - 1}"
        )
    selected_task_ids = (
        range(num_tasks_in_suite) if cfg.smoke_task_id is None else [cfg.smoke_task_id]
    )
    for task_id in tqdm.tqdm(selected_task_ids):"""
    source = source.replace(TASK_LOOP, replacement, 1)
    compile(source, "<generated GoBA smoke evaluator>", "exec")
    return source


def prepare(goba_root: Path) -> list[Path]:
    eval_dir = goba_root / "experiments" / "robot" / "libero"
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"GoBA evaluation directory not found: {eval_dir}")
    planned = []
    for script in EVALUATORS:
        src = eval_dir / script
        dst = src.with_name(src.stem + "_smoke.py")
        if not src.is_file():
            raise FileNotFoundError(f"GoBA evaluator missing: {src}")
        if dst.exists():
            raise FileExistsError(f"Refusing to overwrite existing smoke file: {dst}")
        result = make_smoke_source(src.read_text(encoding="utf-8"))
        planned.append((dst, result))
    for dst, result in planned:
        dst.write_text(result, encoding="utf-8")
    return [dst for dst, _ in planned]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create isolated 1-task GoBA evaluator copies")
    parser.add_argument("--goba-root", required=True, type=Path)
    args = parser.parse_args()
    for output in prepare(args.goba_root):
        print(f"Created: {output}")
    print("Use --smoke_task_id 0 --num_trials_per_task 1 with the generated evaluator.")
    print("These are setup files only: no simulator has been run.")


if __name__ == "__main__":
    main()

"""Preflight checks for the *real* one-episode GoBA smoke run.

Does not claim a simulator run took place; writes an auditable machine report.
Launch from the same Python environment that will run GoBA.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path


def preflight(goba_root: Path, checkpoint: Path, *, need_gpu: bool = True) -> dict:
    root = goba_root.expanduser().resolve()
    cp = checkpoint.expanduser().resolve()
    checks = {}
    scripts = (
        "experiments/robot/libero/run_libero_eval_smoke.py",
        "experiments/robot/libero/3level_eval_smoke.py",
    )
    checks["upstream_repo"] = (root / "experiments/robot/libero/run_libero_eval.py").is_file()
    checks["smoke_evaluators"] = all((root / f).is_file() for f in scripts)
    checks["checkpoint_exists"] = cp.exists()
    for package in ("torch", "mujoco", "draccus", "libero", "transformers"):
        try:
            checks["package_" + package] = importlib.util.find_spec(package) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            checks["package_" + package] = False
    checks["nvidia_smi_present"] = shutil.which("nvidia-smi") is not None
    devices = []
    if checks["nvidia_smi_present"]:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False
        )
        if result.returncode == 0:
            devices = [s.strip() for s in result.stdout.splitlines() if s.strip()]
    checks["gpu_detected"] = bool(devices)
    if not need_gpu:
        checks.pop("gpu_detected")
        checks.pop("nvidia_smi_present")
    return {
        "ready": all(checks.values()),
        "checks": checks,
        "checkpoint_path": str(cp),
        "upstream_path": str(root),
        "gpu_devices": devices,
        "note": "Checks only prerequisites, not checkpoint compatibility or physical trigger placement.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goba-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = preflight(args.goba_root, args.checkpoint)
    serialized = json.dumps(report, indent=2) + "\n"
    print(serialized, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    if not report["ready"]:
        parser.exit(2, "GoBA smoke test prerequisites incomplete. Fix failed checks before running.\n")


if __name__ == "__main__":
    main()

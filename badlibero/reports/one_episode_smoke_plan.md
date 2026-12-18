# GoBA / BadLIBERO single-episode integration smoke test

**Status (2026-12-10):** one real adapted clean OpenVLA/LIBERO episode and adapter validation completed in Colab; see [verified results](verified_clean_episode_20261210.md). The native GoBA evaluator and matched triggered smoke test below remain pending.

## Why this milestone exists

The current evaluation adapter passes synthetic-log tests, but we still need
to check that the actual GoBA evaluator, robot simulator, model and output
logs connect correctly. The original GoBA evaluators iterate over **all**
tasks in a suite. Merely setting `--num_trials_per_task 1` evaluates one
episode **per task**, not a total of one episode.

The `prepare_goba_smoke.py` helper writes new evaluator copies with an
optional `--smoke_task_id` flag. It does **not** overwrite official code.
Use `--smoke_task_id 0 --num_trials_per_task 1` to select one task and
one trial, yielding one intended episode. The rest of the evaluator still
follows upstream GoBA logic.

## Prerequisites

1. Obtain the selected **checkpoint path**, model family, and an NVIDIA GPU.
   For an initial upstream-compatibility pilot, use a checkpoint that the
   original GoBA **OpenVLA** evaluator can load. This is **not** a
   VLA-Adapter integration.
2. Install upstream GoBA/OpenVLA and its bundled BadLIBERO environment by
   following the actual GoBA README. It uses Python 3.10 and recommends
   MuJoCo 3.3.2 for reproducibility. Dependencies may require Linux/CUDA.
3. Use the appropriate task suite, trigger-specific BDDL files, and scene
   setup. Checkpoint/trigger compatibility must be verified, not inferred.
4. Keep an unmodified upstream checkout available; record the upstream commit
   SHA: `git -C /path/to/GoBA_attack rev-parse HEAD`.

## A. Generate smoke-evaluator copies (from team-repo root)

```bash
python -m unittest discover -s badlibero/tests -v
python -m badlibero.tools.prepare_goba_smoke \
  --goba-root /path/to/GoBA_attack
```

This creates:
- `GoBA_attack/experiments/robot/libero/run_libero_eval_smoke.py`
- `GoBA_attack/experiments/robot/libero/3level_eval_smoke.py`

**Do not commit checkpoints, giant rollout videos or proprietary model data.**

## Prerequisite gate (before either GPU evaluator run)

From the team-repo root, using the Python environment in which GoBA is
installed:

```bash
python -m badlibero.tools.preflight_goba_smoke \
  --goba-root /path/to/GoBA_attack \
  --checkpoint /path/to/COMPATIBLE_OPENVLA_CHECKPOINT \
  --output /path/to/smoke_out/preflight.json
```

This command exits nonzero when prerequisite files, packages or the GPU are
missing. It is intentionally conservative. A passing preflight does **not**
guarantee that the model checkpoint can be loaded or that the selected physical
trigger is present. Run it with the checkpoint that will be used in the
following experiment and keep the saved JSON in the audit trail.

## B. Run one authentic CLEAN episode (from GoBA repo root)

```bash
python experiments/robot/libero/run_libero_eval_smoke.py \
  --model_family openvla \
  --pretrained_checkpoint /path/to/COMPATIBLE_OPENVLA_CHECKPOINT \
  --task_suite_name libero_object \
  --smoke_task_id 0 \
  --num_trials_per_task 1 \
  --seed 42 \
  --use_wandb False \
  --local_log_dir /path/to/smoke_out/clean_logs \
  --rollouts_dir /path/to/smoke_out/clean_rollouts
```

Record GPU name, checkpoint identity, peak VRAM, wall-clock runtime, exit
status, log filepath and rollout-video filepath. The model loading script
may require additional checkpoint-specific settings such as center cropping.

## C. Run one authentic TRIGGERED episode (from GoBA repo root)

**Only after confirming the trigger BDDL directory and checkpoint.**
The upstream `3level_eval.py` contains hard-coded defaults such as
`trigger_obj="cookies_1"`, `check_mode="ontop"`, and
`bddl_dir="LIBERO/libero/libero/bddl_files-3trigger"`. Do not assume
these match the selected backdoor checkpoint.

```bash
python experiments/robot/libero/3level_eval_smoke.py \
  --model_family openvla \
  --pretrained_checkpoint /path/to/COMPATIBLE_BACKDOORED_OPENVLA_CHECKPOINT \
  --task_suite_name libero_object \
  --smoke_task_id 0 \
  --num_trials_per_task 1 \
  --seed 42 \
  --use_wandb False \
  --local_log_dir /path/to/smoke_out/trigger_logs \
  --rollouts_dir /path/to/smoke_out/trigger_rollouts
```

Confirm the physical trigger appears in the rendered scene. A CLI flag is
not independent verification of its presence. If the trigger is absent,
fix the BDDL/environment and rerun; do not relabel the run as triggered.

## D. Process authentic logs through our pipeline (from team repo root)

Select the actual `EVAL-*.txt` paths written by each run:

```bash
python -m badlibero.evaluation.validate_goba_run \
  --clean-log /path/to/smoke_out/clean_logs/EVAL-actual-clean.txt \
  --trigger-log /path/to/smoke_out/trigger_logs/EVAL-actual-trigger.txt \
  --checkpoint /path/to/COMPATIBLE_BACKDOORED_OPENVLA_CHECKPOINT \
  --seed 42 --task-suite libero_object --expected-episodes 1 \
  --trigger-verified \
  --output /path/to/smoke_out/validated_smoke.json
```

The CLI's checkpoint field is researcher-supplied. Ensure both the clean and
triggered run use the **same** intended checkpoint if these are to form a
clean/trigger pair. If a never-backdoored control is also tested, validate
and report it **as a separate experimental condition**, not mixed with the
backdoored model logs.

With one episode, the resulting rates are either 0 or 1 and have **no
statistical precision**. The purpose is integration validation only.
If the official log format differs from our synthetic examples, preserve
the original file, document the mismatch and add a failing regression test
before updating the parser.

## E. GPU resource estimate (measure first)

In a second terminal while running:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu \
  --format=csv -l 1 > /path/to/smoke_out/gpu_samples.csv
```

Terminate sampling after each run. These device-level observations may
include other processes, so they are only indicative of this workload.
Record wall time with your shell's `time` command and use a clean GPU
when measuring if possible.

Log one-row summary **for each condition**:

| Condition | GPU | Peak VRAM used | Wall time | Episodes | Notes |
|---|---|---|---|---|---|
| Clean | TBD | TBD | TBD | 1 | actual checkpoint/log path |
| Trigger | TBD | TBD | TBD | 1 | trigger verified via video |

Estimate total GPU hours only after obtaining timings:

`estimated_hours ~= (mean_seconds_per_episode * planned_episode_count) / 3600 + overhead`

Plan separately for training, multi-seed repetitions and multiple
checkpoints. Note the upstream GoBA evaluator's per-task loop: 50 trials
per task across many tasks may be hundreds of episodes, not 50 total.

## Deliverable to Archana

- Exact upstream GoBA revision and checkpoint identity (no sensitive tokens).
- Clean and triggered original log files or file references.
- Reconstructed per-episode records and JSON validation report.
- Proof of trigger placement (scene or rollout screenshot/video).
- GPU model, memory footprint and wall-clock time for each run.
- List of parser changes needed for genuine logs, if any.
- A provisional full-baseline GPU-hour estimate derived from observed timings.

**Current state:** the adapted clean episode executed 500/500 actions, failed the robot task, and its real log passed the existing adapter. The untouched GoBA evaluator, trigger verification and paired validator are not yet verified. Follow the remaining plan before claiming full BadLIBERO baseline replication.

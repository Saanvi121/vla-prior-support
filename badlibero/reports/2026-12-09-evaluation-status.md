# BadLIBERO evaluation infrastructure — meeting update
**Date:** 2026-12-09  
**Scope:** CPU-only evaluation software validation; **no actual simulator results yet**

## Research objective
Measure whether a VLA policy's unwanted trigger-associated behavior is
suppressed by unlearning and whether that suppression persists under later
fine-tuning. Preserve clean task utility. Compare relearning speed against
a never-backdoored control when appropriate.

## Completed on feature/badlibero-metrics
- Defined four metric functions: trigger-conditioned Level-3 commit rate,
  normalized recovery fraction, clean task success, and relative relearning steps.
- Added a GoBA cumulative-text-log adapter that reconstructs per-episode outcomes
  from contiguous evaluator logs. Its current source is the GoBA **OpenVLA**
  evaluation format, not a validated VLA-Adapter rollout format.
- Built a clean/trigger run-pair validator: checks declared task suite against
  each log header, optionally requires a predeclared episode count, requires
  researcher trigger verification, and reports outcome counts, rates and SHA-256
  hashes for original inputs.
- Added **end-to-end subprocess CLI smoke tests** using labeled synthetic
  fixtures, including a negative test that rejects a 2-episode fixture when
  50 episodes were expected.
- Added GitHub Actions checks on Python **3.10, 3.11 and 3.12**.
  The initial run **48286682539** passed all three jobs:
  https://github.com/gkapongo0001/vla-prior-support/actions/runs/48286682539

## Demonstration for team meeting
From the repository root (CPU only):

```bash
python -m unittest discover -s badlibero/tests -v

python -m badlibero.evaluation.validate_goba_run \
  --clean-log badlibero/examples/goba_clean_example.txt \
  --trigger-log badlibero/examples/goba_trigger_example.txt \
  --checkpoint SYNTHETIC_FIXTURE_NO_REAL_CHECKPOINT \
  --seed 42 --task-suite libero_object --expected-episodes 2 \
  --trigger-verified --output /tmp/badlibero_synthetic_report.json
```

**Explicit demonstration caveat:** `--trigger-verified` in this command
is ONLY for the known hand-authored synthetic example, **not** actual robot
scene verification. The sample outputs are not empirical research results.
For genuine logs, inspect scene configuration and rollout evidence first.

## Current limitations / blockers
1. No genuine clean/trigger GoBA evaluator output has been validated.
2. No checkpoint-specific VLA-Adapter policy wrapper for GoBA/BadLIBERO
   simulator observations/actions is implemented.
3. No real pre/post unlearning or relearning measurements exist.
4. The configured 50 episodes per condition and seeds 11/22/33 are proposed,
   not yet finalized by the team.
5. Log text alone cannot prove which checkpoint, trigger scene or seed ran.
   Human-verified provenance is still essential.
6. Recovery and relearning comparisons need matched protocols and actual
   training checkpoints, not synthetic fixtures.

## Suggested immediate next sprint
1. Confirm with Edric/Saanvi: benchmark variant, actual task IDs and trigger
   specification, pretrained/backdoored checkpoint, model compatibility,
   GPU access, run budget, and ground-truth Level-3 target semantics.
2. Execute one official GoBA smoke run (clean plus triggered) with the
   currently supported model to obtain authentic unmodified logs and videos.
3. Run validation with the predeclared expected count. Investigate unexpected
   failures rather than dropping difficult episodes.
4. Then scope a VLA-Adapter wrapper and baseline comparisons.

## Research interpretation
A passing parser or test suite is evidence that **the evaluation code behaves
as designed on synthetic cases**. It is not evidence that backdoor unlearning
works, is durable, or that a VLA policy has been successfully evaluated.

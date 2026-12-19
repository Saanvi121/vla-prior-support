# Verified clean OpenVLA–LIBERO rollouts, official protocol (2026-12-18)

**Run:** `clean_libero_object_openvla_official_20261218_151126_29068128` | **GPU:** Colab Tesla T4 | **Result:** 4/5 clean task successes

Follow-up to the [2026-12-10 single episode](verified_clean_episode_20261210.md), which failed (0/1), and to the [protocol note](clean_rollout_protocol_fix_20261218.md). This run tested whether the failure came from our pipeline.

## Outcome

Under OpenVLA's official LIBERO protocol (fixed benchmark layouts, 280-step budget), the clean checkpoint succeeded in 4 of 5 episodes. The precision was the same historical 4-bit setting used on 12-10. OpenVLA reports about 88% on LIBERO-Object at full precision. This run supports two conclusions:

- The pipeline works: model loading, preprocessing, action post-processing, success detection, logging and the adapter.
- The 12-10 failure most likely came from the seeded-reset object placement GoBA uses, not from 4-bit quantization or image preprocessing.

Five episodes on one task do not measure a precise success rate.

| Episode | Fixed layout | Result | Model steps | Wall time | Mean inference | Mean simulator | Video |
|---|---|---|---|---|---|---|---|
| 1 | 0 | success | 230 | 30.26 min | 2.79 s | 0.41 s | `episode_01_success_True.mp4` |
| 2 | 1 | success | 158 | 18.69 min | 2.85 s | 0.41 s | `episode_02_success_True.mp4` |
| 3 | 2 | success | 157 | 24.19 min | 2.71 s | 0.38 s | `episode_03_success_True.mp4` |
| 4 | 3 | **failure** (step limit) | 280 | 29.08 min | 2.76 s | 0.35 s | `episode_04_success_False.mp4` |
| 5 | 4 | success | 141 | 10.36 min | 2.72 s | 0.36 s | `episode_05_success_True.mp4` |

## Settings (from `summary.json`)

| Field | Value |
|---|---|
| Checkpoint | `openvla/openvla-7b-finetuned-libero-object` @ `287d6cfd` |
| GoBA repo | `c514afc` |
| Task | LIBERO-Object task 0: pick up the alphabet soup and place it in the basket |
| Protocol | `openvla_official`: `set_init_state(layout i)`, 280 steps, 10 settling steps |
| Precision | `4bit_fp32compute` (4-bit weights, float32 compute, float16 inputs), eager attention |
| Seed | 42 |
| Peak allocated GPU memory | 4.83 GiB |
| Model load | 180 s |
| Total model-controlled actions | 966 |

## Verification (all passed in Colab)

- **Step 30:** checked all 966 trace records against `summary.json` and `evaluation.log`. Episode numbering and step sequences are contiguous, every action is finite and 7-dimensional, termination reasons agree with the last record, and each episode's trace uses its own fixed layout.
- **Step 30B:** SHA-256 verification of all 14 run files in Drive, including the 5 videos.
- **Step 31:** the unchanged GoBA log adapter (commit `af6da29`) parsed `evaluation.log` into 5 standardized records that match the simulator's per-episode outcomes. Clean task success rate is 0.8.

## Timing: where the time goes

Model inference was 2.71–2.85 s/step in every episode. Simulator stepping was 0.35–0.41 s/step. So compute was about 3.15 s/step, matching the 12-10 run's 3.05 s/step.

Measured wall time was 6.99 s/step. The roughly 3.8 s/step difference is I/O overhead, not GPU work. This run wrote its trace and summary directly to Google Drive, and Drive writes were slow: one 2 KB summary update took about 1.5 minutes. The 12-10 run wrote locally and copied to Drive afterwards.

Projected rollout cost for 100 episodes at the observed 80% success rate (T4, this 4-bit setting, model loading excluded):

| Basis | Per episode | 100 episodes |
|---|---|---|
| Wall time as measured (includes Drive I/O) | 23.2 min | 38.7 h |
| Compute only (inference + simulator) | 10.1 min | 16.9 h |
| 12-10 estimate (every episode 500 steps) | 25.4 min | 42.4 h |

The compute-only line is the one to use for GPU planning. It requires writing evidence to local disk during the run and copying it to Drive once at the end.

## Evidence location

`MyDrive/BadLIBERO_Research/evaluation_runs/clean_libero_object_openvla_official_20261218_151126_29068128/`:
- `summary.json`
- `action_trace.jsonl`
- `evaluation.log`
- `standardized_episodes.json`
- `adapter_validation.json`
- `console.log`
- `command.json`
- `environment.txt`
- `gpu.txt`
- `step29_executed.py` (the exact executed source)
- the five episode videos

## Caveats

- One task, five layouts (0–4), one seed, 4-bit precision. Repeating with `bf16` on an L4/A100 would isolate any quantization effect.
- In this run the top-level `summary.json` field `success: false` means "not every episode succeeded". It has since been renamed to `all_episodes_succeeded`. Use the per-episode records.
- The Colab copy of the notebook had one extra cell writing the LIBERO config, added during the run. The repo notebook now does this inside the install cell.
- This is the adapted clean evaluator, not GoBA's native evaluator, and there is no trigger condition. The native GoBA smoke test and VLA-Adapter integration are the next steps.

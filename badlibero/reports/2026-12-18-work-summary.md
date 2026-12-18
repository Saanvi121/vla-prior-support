# Work summary, 2026-12-18: changes, improvements and experiment results

Branch: `fix/clean-episode-eval-fidelity` (6 commits). This note records what was changed and why, which of Saanvi's concerns each change answers, and what the GPU experiment showed.

## 1. Starting point: Saanvi's concerns after merging PR #1

1. The clean episode failed (0/1). She suspected 4-bit quantization or image preprocessing.
2. 25 minutes per episode is too expensive, and VLA-Adapter should be faster.
3. Knife vs mug triggers are a useful "meaningful vs neutral" comparison. She will score them herself.
4. Agreed starting point: LIBERO-Object and the official VLA-Adapter checkpoint.
5. Go ahead with the native GoBA smoke test.
6. Write the GPU request together.

## 2. Changes and improvements, and the concern each one answers

### 2.1 The evaluation protocol is now an explicit choice (concern 1)

**Problem found.** The 12-10 run used GoBA's protocol: objects placed by a seeded random reset, 500-step budget. The clean OpenVLA checkpoint's published success rate was measured under a different protocol, OpenVLA's own: fixed benchmark layouts, 280 steps. So the 0/1 result could not tell us whether the pipeline was broken.

**Change.** `--protocol` is now a required flag:
- `goba`: seeded reset, 500 steps, matching the GoBA evaluator.
- `openvla_official`: LIBERO's fixed layouts, 280 steps, matching OpenVLA's benchmark.

Every run records which protocol it used, and the source of that protocol, in `summary.json`.

**Why it matters.** The cause of a failure can now be tested instead of guessed. Comparisons with published numbers are fair only when the protocol matches.

### 2.2 Precision modes are named for what they do (concerns 1 and 2)

**Problem found.** The old default, `baseline_fp32`, actually meant 4-bit weights with float32 compute and float16 inputs. GoBA and OpenVLA use unquantized bf16. The name hid the setting Saanvi was asking about.

**Change.** `--precision` replaces the old flag:
- `4bit_fp32compute`: the historical setting.
- `4bit_fp16compute`.
- `bf16`: matches GoBA and OpenVLA.

The old values still work. The `bf16` mode refuses to start on a GPU that can't support it, instead of failing halfway through a run.

### 2.3 Several episodes per run, with timing built in (concerns 1, 2 and 6)

**Problem found.** One episode gives a single yes/no, and Colab reported only wall time. Neither is enough to judge success or cost.

**Change.**
- `--episodes N` runs N episodes with the model loaded once.
- `summary.json` now records, for each episode: the result, the steps taken, the inference time and the simulator time.
- A `timing` block projects GPU-hours for 100 episodes at the observed success rate.

**Why it matters.** The GPU request can now be based on measured numbers rather than extrapolated ones.

### 2.4 A video of every episode (concern 1, verifiability)

Each episode saves an MP4 of the robot's camera, named with its result, for example `episode_04_success_False.mp4`. Anyone can watch what the robot actually did.

### 2.5 Bug fix found on the real GPU: LIBERO's first-run question

LIBERO asks "Do you want to specify a custom path…? (Y/N)" the first time it is imported. Inside our script that crashed the setup with an `EOFError`. The notebook now writes LIBERO's config file explicitly before importing, and the paths are printed for the record.

### 2.6 Speed fix found on the real GPU: Drive writes doubled the wall time (concern 2)

**Problem found.** The run wrote its action log to Google Drive after every step. The model's work took ~3.15 s per step, but wall time was ~7 s per step. One 2 KB file took about 1.5 minutes to save.

**Change.** Runs now write to local disk, and Step 30B copies everything to Drive once at the end, with checksum checks.

**Why it matters.** This should roughly halve wall time and Colab cost. It has not been re-measured yet.

### 2.7 Clearer result fields

The top-level `summary.json` field `success: false` looked like "the run failed" when it meant "not every episode succeeded". It is now `all_episodes_succeeded`. The last episode's termination reason is now `last_episode_termination_reason`.

### 2.8 Safety nets

- 19 new CPU tests cover protocols, precision, layouts, completeness rules, log format and timing maths. All 81 tests pass, and CI runs them on Python 3.10–3.12.
- A test fails if the notebook's embedded copy of the script drifts from the file in the repo.
- A test confirms a multi-episode log still parses with the existing GoBA log adapter.

## 3. The experiment and what it showed

**Setup.** Colab Tesla T4.
- **Checkpoint:** `openvla-7b-finetuned-libero-object` @ `287d6cfd`.
- **Task:** LIBERO-Object task 0, "pick up the alphabet soup and place it in the basket".
- **Protocol:** `openvla_official`, fixed layouts 0–4.
- **Model settings:** the same 4-bit setting as the 12-10 run, seed 42.

### 3.1 Results: 4 of 5 episodes succeeded

| Episode | Layout | Result | Steps | Wall time | Model time/step |
|---|---|---|---|---|---|
| 1 | 0 | success | 230 | 30.3 min | 2.79 s |
| 2 | 1 | success | 158 | 18.7 min | 2.85 s |
| 3 | 2 | success | 157 | 24.2 min | 2.71 s |
| 4 | 3 | failure (ran out of steps) | 280 | 29.1 min | 2.76 s |
| 5 | 4 | success | 141 | 10.4 min | 2.72 s |

### 3.2 What the results mean

- **The pipeline works.** Model loading, image preprocessing, action conversion, success detection, logging and the GoBA log adapter all produced correct results on real hardware.
- **Quantization and preprocessing were not the cause of the 12-10 failure.** The same settings succeeded 4 times out of 5. The most likely cause is GoBA's random object placement. That is not yet proven: the 12-10 run was a single episode.
- **80% is in line with the model.** OpenVLA reports ~88% on LIBERO-Object at full precision. One failure in five is normal, not a fault.
- **The failure was useful.** Episode 4 exercised the failed-episode path end to end: it hit the step limit, was recorded, logged and counted correctly. That path had never run before.

### 3.3 How the results were verified

Every step passed in Colab:
- **Step 30** checked all 966 recorded actions against the summary and the log: numbering, valid values, and outcomes matching the final step.
- **Step 30B** confirmed the SHA-256 checksums of all 14 files in Drive, including the 5 videos.
- **Step 31** had the unchanged GoBA log adapter rebuild all 5 outcomes from the log. It matched the simulator exactly, with a clean success rate of 0.8.

### 3.4 What it really costs (concerns 2 and 6)

| Measure | Value |
|---|---|
| Model inference per step | 2.71–2.85 s (same as 12-10's 3.05 s total) |
| Simulator per step | 0.35–0.41 s |
| Compute cost, 100 episodes at 80% success | **~16.9 GPU-hours** on a T4 |
| Earlier estimate (every episode 500 steps) | 42.4 GPU-hours |
| Peak GPU memory | 4.83 GiB |

The 25-minute episode from 12-10 was a failure that used the whole 500-step budget. Successful episodes average ~172 steps, about 9 minutes of compute.

### 3.5 Evidence

The run folder in Google Drive is `BadLIBERO_Research/evaluation_runs/clean_libero_object_openvla_official_20261218_151126_29068128/`. It contains:
- the summary
- the full action trace
- the log
- the adapter output
- the exact executed script
- the environment and GPU details
- the 5 videos

The detailed report is [verified_clean_rollouts_20261218.md](verified_clean_rollouts_20261218.md).

## 4. Research done for the next steps (concerns 2, 4 and 5)

**VLA-Adapter** (`OpenHelix-Team/VLA-Adapter` @ `23fa0c9`):
- **Checkpoint:** `VLA-Adapter/LIBERO-Object` (99.2% reported). The `-Pro` version reports 99.6%.
- **Protocol:** its official evaluator uses the same fixed layouts and 280 steps as our verified run, so the comparison can be matched.
- **Chunking:** it predicts **8 actions per model call** and executes all 8, about 8× fewer calls than OpenVLA, on top of its much smaller backbone.
- **Inputs:** two camera images and the robot's joint state.
- **Precision:** bf16 is hard-coded, so it needs an L4 or A100 to run as published.
- **Environment:** its own LIBERO and model code conflict with GoBA's, so it needs a separate Python environment.

**GoBA:**
- The native evaluator hard-codes FlashAttention 2, so it also needs an L4 or A100.
- The authors released **no backdoored checkpoint**. The triggered test needs one trained, which is 7B fine-tuning on an A100-class GPU and belongs in the GPU request.

## 5. Where we stand

| Concern | Status |
|---|---|
| 1. Failed clean episode | **Mostly resolved.** 4/5 under the official protocol. Still to do: confirm with a few `goba`-protocol episodes (free T4), and compare 4-bit with bf16 (L4). |
| 2. Cost, and the switch to VLA-Adapter | **Cost explained and measured, I/O fixed.** The VLA-Adapter integration and benchmark have not started (needs an L4). |
| 3. Knife vs mug | Saanvi's to score. The scene files are `bddl_files-knife(_eval)` and `bddl_files-mug(_eval)` in GoBA's BadLIBERO. |
| 4. Shared checkpoint | Identified: `VLA-Adapter/LIBERO-Object`. |
| 5. Native GoBA smoke test | **Blocked** until an L4 is available. The triggered version also needs a trained backdoored checkpoint. |
| 6. GPU request | **Ready to draft** once the VLA-Adapter numbers are in. Evaluation, VLA-Adapter training, backdoor training and unlearning/relearning should be separate lines. |

**Next steps and estimated cost:**
- An L4 session of ~3.5–5 hours covers VLA-Adapter, OpenVLA bf16 vs 4-bit, and the native GoBA test. That is roughly 18–25 Colab compute units, about $2–2.50 of a ~$10 pack, at current Colab rates, to be checked when buying.
- The `goba`-protocol confirmation runs on the free T4.

**Limits of what we can claim:** one task, five layouts, one seed and 4-bit only. That is enough to show the pipeline works, not enough for a precise success rate. It is also the adapted clean evaluator, not GoBA's native one, with no trigger condition yet.

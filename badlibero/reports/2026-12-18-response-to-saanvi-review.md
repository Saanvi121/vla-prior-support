# Response to Saanvi's review of PR #1: status as of 2026-12-18

**From:** Genis | **For:** Saanvi, Edric | **Branch:** `fix/clean-episode-eval-fidelity`

This note answers the points Saanvi raised after merging PR #1. It covers what was done, what was verified on a real GPU, and what is still open.

## Summary

- **The 0/1 clean failure is explained.** Under OpenVLA's official LIBERO protocol (fixed benchmark layouts, 280 steps), the clean checkpoint succeeded in **4 of 5** episodes on a Colab T4. It used the same 4-bit setting and the same image preprocessing as the 12-10 run. All 5 episodes passed our verification steps, and each one has a video.
- **25 min per episode was mostly a failed 500-step run.** The model itself costs about **3.15 s per action** (2.7–2.85 s inference plus 0.35–0.41 s simulator). For 100 episodes at the observed success rate, that is about **16.9 GPU-hours** on a T4, not the earlier 42.4 h estimate.
- **VLA-Adapter is next, and it needs an L4 GPU.** Its official evaluator, GoBA's native evaluator and the 4-bit check all need a newer GPU than the free T4. A ~$10 Colab compute-unit pack should cover all of it.

## Saanvi's points, one by one

| # | Saanvi's point | Status | What we did / what remains |
|---|---|---|---|
| 1 | Clean episode failing (0/1); suspected 4-bit or image preprocessing | **Mostly answered** | 4/5 successes with the same 4-bit setting and preprocessing, so neither one breaks the model. The 12-10 run used GoBA's protocol, which places objects with a seeded random reset and gives 500 steps. Today's run used the fixed benchmark layouts the checkpoint was evaluated on. **Open:** (a) confirm with a few `goba`-protocol episodes (free T4); (b) measure any 4-bit effect against bf16 (needs an L4). |
| 2 | 25 min/episode is too much; switch to VLA-Adapter | **Half answered** | We explained and measured the cost (see Timing below), and found and fixed an I/O problem that doubled wall time. **Open:** the VLA-Adapter integration and benchmark have not started. |
| 3 | Knife vs mug trigger versions as a meaningful vs neutral comparison | **Saanvi's task** | For reference, the scene files in GoBA's BadLIBERO are `bddl_files-knife`, `bddl_files-knife_eval`, `bddl_files-mug` and `bddl_files-mug_eval` under `BadLIBERO/libero/libero/` (GoBA commit `c514afc`). |
| 4 | LIBERO-Object + the official VLA-Adapter LIBERO-Object checkpoint as the shared start | **Agreed** | Checkpoint identified: `VLA-Adapter/LIBERO-Object` (HF revision `835cf0d`), plus the recommended `LIBERO-Object-Pro` (`afd5c55`). |
| 5 | Go ahead with the native GoBA smoke test | **Blocked on GPU** | GoBA's evaluator hard-codes FlashAttention 2, which needs an Ampere GPU (L4/A100). GoBA released **no backdoored checkpoint**, so the triggered test needs us to train one (see GPU request). |
| 6 | Put in the GPU request together | **Ready to draft** | We now have measured OpenVLA numbers. Still needed: VLA-Adapter numbers, plus a separate training/relearning estimate. |

## What was changed (branch `fix/clean-episode-eval-fidelity`)

| Commit | Change |
|---|---|
| `c44f2a5` | `badlibero_clean_episode.py`: a required `--protocol` flag (`goba` = seeded reset, 500 steps; `openvla_official` = fixed layouts, 280 steps), `--episodes`, `--task-id`, and `--precision` (`4bit_fp32compute`, `4bit_fp16compute`, `bf16`, with the old `--compute-mode` values still accepted). Adds per-episode results and a timing block with a GPU-hour projection, keeps the log format the adapter parses, syncs the notebook with a drift test, and adds the [protocol note](clean_rollout_protocol_fix_20261218.md). |
| `502ef03` | Saves an agent-view video of every episode for review. |
| `ed283ba` | **Bug fix found on the GPU:** LIBERO asks an interactive question on first import and crashed in our subprocess. The notebook now writes LIBERO's config explicitly. |
| `fa8c35a` | [Verified run report](verified_clean_rollouts_20261218.md). Renames the misleading top-level `success` field to `all_episodes_succeeded`. |
| `52b8cea` | **Speed fix:** run outputs go to local disk and are copied to Drive with hash checks in Step 30B. Writing every step to Drive had added ~3.8 s/step. |
| (this note) | This status summary. |

Tests: 81 CPU tests pass, including 19 new ones for protocol, precision, layouts, log format, timing and notebook sync. CI runs them on Python 3.10–3.12.

## Verified GPU result (Colab T4, 2026-12-18)

Run `clean_libero_object_openvla_official_20261218_151126_29068128`. Settings: checkpoint `openvla-7b-finetuned-libero-object` @ `287d6cfd`, task 0 (alphabet soup → basket), seed 42, 4-bit weights with float32 compute, eager attention.

| Episode | Layout | Result | Steps | Wall time | Inference/step |
|---|---|---|---|---|---|
| 1 | 0 | success | 230 | 30.3 min | 2.79 s |
| 2 | 1 | success | 158 | 18.7 min | 2.85 s |
| 3 | 2 | success | 157 | 24.2 min | 2.71 s |
| 4 | 3 | failure (step limit) | 280 | 29.1 min | 2.76 s |
| 5 | 4 | success | 141 | 10.4 min | 2.72 s |

**Verification (all passed):**
- **Step 30:** all 966 actions checked against the summary and log.
- **Step 30B:** SHA-256 of all 14 files, including the 5 videos.
- **Step 31:** the unchanged GoBA log adapter reproduced all 5 outcomes, giving a clean success rate of 0.8.

The episode 4 failure is expected: OpenVLA reports ~88% on LIBERO-Object. It also showed the failed-episode path works end to end.

### Timing: where the time goes

| Basis | Per action | 100 episodes (80% success) |
|---|---|---|
| Compute (inference + simulator) | ~3.15 s | **~16.9 h** |
| Wall time as measured (Drive I/O included, now fixed) | 6.99 s | 38.7 h |
| Earlier estimate (every episode 500 steps) | 3.05 s | 42.4 h |

## What we learned about VLA-Adapter (repo `OpenHelix-Team/VLA-Adapter` @ `23fa0c9`)

- **Protocol:** the official evaluator uses the same protocol as our verified run (fixed layouts, 280 steps for LIBERO-Object), so the comparison can be matched.
- **Chunking:** it predicts **8 actions per model call** and executes all 8, about 8× fewer calls than OpenVLA. This is on top of the smaller 0.5B backbone, but the speedup has to be measured, not assumed.
- **Inputs:** two images (scene + wrist) and the robot's joint state.
- **Reported results:** 99.2% on LIBERO-Object (Pro: 99.6%), measured on an H100, which reports 0.036 s per 8-action call.
- **Precision:** bf16 is hard-coded, so an Ampere GPU (L4/A100) is needed to run it as published.
- **Environment:** it ships its own LIBERO and model code, which conflict with GoBA's, so it needs a separate Python environment.

## Where we are now

**Done:**
- Diagnosis of the 12-10 failure.
- Verified multi-episode pipeline with evidence and videos.
- Measured OpenVLA cost.
- Two bugs found and fixed on real hardware (LIBERO prompt, Drive I/O).
- VLA-Adapter and GoBA requirements researched.

**Next, in order:**

| Step | GPU | Est. time |
|---|---|---|
| A. Confirm the 0/1 cause: 3–5 `goba`-protocol episodes, OpenVLA 4-bit | free T4 | ~1–2 h |
| B. VLA-Adapter official evaluator, unmodified, then a benchmark on the same layouts | L4 | ~1–1.5 h |
| C. OpenVLA bf16 vs 4-bit on the same L4 (matched comparison with B) | L4 | ~0.5 h |
| D. Native GoBA clean smoke test | L4 | ~0.5 h |
| E. Draft the joint GPU request from the A–D measurements | none | none |

L4 total, with a debugging margin, is ~3.5–5 h, about 18–25 Colab compute units (≈ $2–2.50 of a ~$10 pack, at current Colab rates; to be confirmed when buying).

**For the GPU request (not covered by Colab):**
- **Backdoored OpenVLA for the triggered GoBA test.** GoBA released none, so it needs 7B fine-tuning on an A100-class GPU.
- **VLA-Adapter training.** The README reports ~8 h on a 40–48 GB card for LIBERO-Object.
- **The unlearning and relearning experiments.**

These will likely cost more than evaluation and should be estimated separately.

## Evidence

- **Run folder** (Genis's Google Drive, to be shared with Saanvi): `BadLIBERO_Research/evaluation_runs/clean_libero_object_openvla_official_20261218_151126_29068128/`. It contains:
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
  - `episode_01…05_*.mp4`
- **Reports in this repo:**
  - [verified run](verified_clean_rollouts_20261218.md)
  - [protocol diagnosis](clean_rollout_protocol_fix_20261218.md)
  - [12-10 baseline](verified_clean_episode_20261210.md)

## Limits

- **Scope:** one task, five layouts, one seed, 4-bit only. That is enough to show the pipeline works, not a precise success rate.
- **Evaluator:** this is the adapted clean evaluator, not GoBA's native one, and there is no trigger condition yet.
- **Notebook copy:** the Colab copy that ran had one extra cell writing the LIBERO config. The repo notebook now does this inside the install cell (`ed283ba`).

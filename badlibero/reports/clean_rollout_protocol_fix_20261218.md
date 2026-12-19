# Clean rollout: protocol, precision and timing changes (2026-12-18)

Follow-up to Saanvi's review of the [2026-12-10 clean episode](verified_clean_episode_20261210.md): the clean OpenVLA LIBERO-Object checkpoint failed its only episode (0/1), and the episode took 25 minutes. No new GPU run backs this note. It records what was changed and why, and what should be run next.

## What differed from the reference evaluators

Checked against GoBA's evaluator at the pinned commit `c514afc` and OpenVLA's own LIBERO evaluator:

| Setting | 2026-12-10 run | GoBA `run_libero_eval.py` | OpenVLA benchmark |
|---|---|---|---|
| Object layout | `env.seed(42)` + `env.reset()` | same (`set_init_state` commented out) | fixed layout `set_init_state(initial_states[i])` |
| Step budget, LIBERO-Object | 500 | 500 | 280 |
| Weights | 4-bit, bitsandbytes default **float32** compute | bf16, no quantization | bf16, no quantization |
| Inputs | float16 | bf16 | bf16 |
| Attention | eager (T4) | flash_attention_2 | flash_attention_2 |

The 2026-12-10 run already followed GoBA on layout and step budget. It differed from both evaluators on precision. The clean checkpoint's published LIBERO-Object success rate was measured under the OpenVLA protocol (fixed layouts), which GoBA does not use.

So the 0/1 failure has three candidate causes, and a single episode cannot tell them apart:

1. Seeded-reset layouts are harder for this checkpoint than the fixed benchmark layouts.
2. 4-bit weights with fp16 inputs degrade the policy.
3. One unlucky episode.

## Changes in `experiments/badlibero_clean_episode.py`

- `--protocol` is now **required**: `goba` (seeded reset, 500 steps) or `openvla_official` (fixed layouts, 280 steps). Both are recorded in `summary.json` along with their source.
- `--episodes N` and `--init-state-start` run several episodes with the model loaded once. Under `openvla_official`, episode *i* uses fixed layout `start + i` (LIBERO has 50 per task). `--task-id` selects the task.
- `--precision` replaces `--compute-mode`:
  - `4bit_fp32compute` is the historical setting, formerly `baseline_fp32`.
  - `4bit_fp16compute` was formerly `fp16`.
  - `bf16` is new and matches GoBA/OpenVLA. It refuses to start on GPUs without native bf16 or with under 17 GiB, so it will not run on a T4.
  - The old `--compute-mode` values still work and map to the same settings.
- `--max-steps` can only shorten the protocol budget. A shortened run is labelled `calibration_only`, replacing the old rule that hard-coded 500.
- `summary.json` now includes per-episode results and a `timing` block: mean seconds per step, mean seconds for a successful episode, and a projected rollout GPU-hours figure for 100 episodes. That projection uses the observed success rate and charges every failure the full step budget.
- `evaluation.log` keeps GoBA's cumulative counters, one block per episode, so the existing adapter parses it unchanged. A test covers this.
- The smoke-test notebook embeds the same source, and a unit test fails if the two drift apart. The notebook's Step 30 and Step 31 checks now verify every episode.

## Recommended next runs

| Run | Protocol | Precision | GPU | Question it answers |
|---|---|---|---|---|
| A | `openvla_official`, 10 episodes | `bf16` | L4/A100 | Is the pipeline sound? Expect most episodes to succeed |
| B | `openvla_official`, 10 episodes | `4bit_fp32compute` | T4 | Does 4-bit alone cause the failures? Compare with A |
| C | `goba`, 10 episodes | `bf16` | L4/A100 | How hard is GoBA's seeded-reset protocol for the clean checkpoint? |

If only a T4 is available, run B and then C with `4bit_fp16compute`. Report the precision alongside any result.

Use the `timing` block from these runs, not the 2026-12-10 extrapolation, for the GPU request. Failed episodes now cost 280 steps instead of 500 under the OpenVLA protocol, and successful episodes end early. The VLA-Adapter switch Saanvi suggested is separate work, and its throughput still has to be measured.

## Not verified

The script and notebook have only been syntax-checked and unit-tested on CPU. None of the runs above has been executed. The `bf16` and `sdpa`/`flash_attention_2` loading paths have not been exercised with this OpenVLA snapshot.

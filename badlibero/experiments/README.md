# Clean one-episode smoke test

Run the [Colab notebook](../notebooks/BadLIBERO_GoBA_One_Episode_Smoke_Test.ipynb) in order on a CUDA-enabled Colab runtime. The notebook installs the pinned research environment and embeds the standalone `badlibero_clean_episode.py` experiment engine; do not run both separately. Follow Steps 30, 30B and 31 to verify and preserve results and exercise the existing adapter.

See the [verified run report](../reports/verified_clean_episode_20261210.md) for the observed historical run, GPU measurements and limitations. The consolidated notebook itself has not been independently GPU-tested. It implements an adapted clean OpenVLA rollout, not the untouched official GoBA evaluator or a VLA-Adapter/backdoor evaluation. No checkpoints or raw traces are included. The original [smoke plan](../reports/one_episode_smoke_plan.md) remains the plan for native and triggered evaluation.

Since 2026-12-18 the engine requires `--protocol goba` (seeded reset, 500 steps, as GoBA) or `--protocol openvla_official` (fixed LIBERO layouts, 280 steps, as OpenVLA's benchmark), runs several episodes with `--episodes`, and selects precision with `--precision`. See [the protocol note](../reports/clean_rollout_protocol_fix_20261218.md) for why, and which runs to do next.

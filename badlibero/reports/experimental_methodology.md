# Experimental methodology — Step 33 (2026-12-14)

## Agreed direction and review gates

Saanvi confirmed consistency of the four evaluation metrics with HazardArena, including recovery fraction R and the relearning threshold at 0.5 of the original commit rate. Retain the existing implementation; compare metric definitions, denominator conventions and threshold handling during review. LIBERO-Object is the proposed pilot suite and the official VLA-Adapter/LIBERO-Object checkpoint (Qwen2.5-0.5B language backbone) is the proposed common reference, subject to checkpoint verification and team sign-off. OpenVLA is a compatibility-test model, not the final comparative research model.

Use the clean reference as the never-learned comparison. Consider a training-matched clean reference as an additional control (proposal, not team-approved). Measure prior support rather than treating recognizable or unrecognizable visual appearance as a proxy. Control task coverage, visual salience, training exposure, initial performance, and random seeds. Dataset inventory and filename matching are verified, but observation-level equivalence and prior-support scores are not.

## Sequence

1. Review the existing clean evaluation and adapter integration; confirm native evaluator compatibility in a single clean smoke episode.
2. Assess the official VLA-Adapter clean policy interface and validate the clean evaluation pathway.
3. Review experimental scope, safety, metrics and resource estimates with the team before any further experiments.

The adapted clean OpenVLA rollout executed 500 actions, with zero task successes in one episode, 25.42 minutes elapsed and 4.83 GiB peak allocated GPU memory on T4 at 4-bit. The existing adapter processed its log unchanged. Native evaluator validation, model integration, observation-level controls and full durability experiments remain pending. Extrapolated GPU hours for 50 or 100 comparable episodes are about 21.2 or 42.4, excluding setup and training; remeasure native evaluation before allocation.

References: [dataset](https://huggingface.co/datasets/ZZR42/BadLIBERO), [model card](https://huggingface.co/VLA-Adapter/LIBERO-Object), [verified run](verified_clean_episode_20261210.md), [dataset report](dataset_investigation.md).

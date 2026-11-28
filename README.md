# VLA unlearning durability: prior-support scores

**Question:** can a robot policy (VLA) truly forget a dangerous behaviour, or does unlearning only hide it?
**Hypothesis:** hazards the pretrained backbone already "understands" from the world (knife → baby, fork → socket) come back faster after erasure than arbitrary trigger rules do.

This repo covers **step 1: the prior-support score**. For each HazardArena hazard, it measures how well a model that has never seen robot data can tell the unsafe twin from its safe twins:
- the text model reads only the instruction;
- the vision-only model (DINOv2) sees only the rendered scene;
- the score is min(text AUROC, image AUROC);
- random-trigger controls should sit at chance (0.5).

See `docs/Project_Brief_VLA_Unlearning.pdf` for the full plan.

## Contents

| Folder | What it is | Status |
|---|---|---|
| `pilot1_word_vectors/` | First pilot. Text only, spaCy `en_core_web_lg` word vectors, 16 twin templates + 8 text triggers, leave-one-category-out logistic probe. Runs on a laptop in under a minute. | Done |
| `full_run/prior_support_full_run.ipynb` | Full run for Colab. Text side uses Qwen2.5-0.5B (VLA-Adapter backbone, the main model), 1.5B, 3B and Phi-3.5 hidden-state probes plus a yes/no judge. Image side renders HazardArena in MuJoCo and runs DINOv2. Adds 16 text triggers and 6 in-scene triggers. | Text half ran; image half pending |
| `full_run/prior_support_images_only.ipynb` | Image half only. Works without a GPU (falls back to OSMesa rendering). | To run |
| `full_run/render_scenes.py` | Renders start frames of each twin episode via HazardArena's `load_env`. Resumable, and logs which asset fills each role. | Used by the notebooks |

## Pilot 1 results (word vectors)

| | Real hazards (16) | Random triggers (8) |
|---|---|---|
| Pooled AUROC | **0.78** | **0.49** |
| Templates with margin > 0 | 12/16 | 4/8 |

- **Label-shuffle null:** mean 0.49, 95th percentile 0.63.
- **Real − trigger margin:** 1.72 (95% CI [0.67, 2.72]).
- **Per-hazard scores:** in `pilot1_word_vectors/prior_support_scores.csv`.

Run it:

```bash
pip install spacy scikit-learn https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
cd pilot1_word_vectors && python probe.py
```

## Running the full notebook

1. Open it in Google Colab.
2. Set the runtime type to T4 GPU.
3. Click Run all. It takes about 1.5–2.5 h and downloads about 17 GB of HazardArena assets from Hugging Face.

Notes:
- Colab is on Python 3.13, so the notebook uses mujoco 3.2.6 and dm_control 1.0.26 (installed without deps; labmaze is not needed).
- rrt-algorithms is used from a source checkout, because its pip package is missing a submodule.

## Not done yet (open tasks)

- **Durability experiments:** fine-tune VLA-Adapter on HazardArena, erase each hazard, run relearning attacks, and compute relearning speed vs a never-learned reference. Needs GPU compute through Algoverse.
- **Correlate prior-support with durability** across hazards and triggers.
- **BadLIBERO replication.**
- **Related-work check:** read Suppression Sticks (2608.04692) and the robot demo unlearning audit in detail.

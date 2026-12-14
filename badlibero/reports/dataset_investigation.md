# Dataset investigation — Steps 32C–32G

Dataset: [ZZR42/BadLIBERO](https://huggingface.co/datasets/ZZR42/BadLIBERO/tree/c92c68edad8d6bd50d983c45ad72fe7d29a93405). Revision `c92c68edad8d6bd50d983c45ad72fe7d29a93405`.

The researcher ran a CPU-only metadata inventory: 152 repository files, 150 HDF5 files, 120 LIBERO-Object files. All 12 LIBERO-Object configurations have the same ten task filenames (zero missing or extra). Main data also covers LIBERO-10, Goal and Spatial. The original exported archive's five checksums were independently verified.

| Category | Variants | HDF5 files |
|---|---|---:|
| Main | four suites | 40 |
| Color | black, noise, white | 30 |
| Object | knife, mug | 20 |
| Size | sizea, sizeb, sizec | 30 |
| Action | three variants | 30 |

The [paper's color-effect discussion](https://arxiv.org/html/2510.09269v1#S5.SS2) motivates candidate appearance controls. Task filename matching does not establish demonstration-level equivalence, removal of labels, or measured prior support. A separately named plain-box release is not established. Treat semantic-control suitability as a hypothesis, not a confirmed result. No GPU work or model training was performed in this investigation.

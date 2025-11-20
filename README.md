# DIME_repo — Project overview

This directory contains a compact copy of data and code used for the DIME/SpatialGlue multimodal spatial transcriptomics project. The layout is intentionally small and organized for reproducible analyses and example workflows.

Contents
--------



- `model/` — Python modules implementing preprocessing, data wiring and training utilities used by the notebooks and main DIME code. Key files:
  - `__init__.py` — package initialiser.
  - `align.py` — functions to align modalities or features.
  - `preprocess.py` — neighbor graph construction, adjacency processing and other preprocessing helpers.
  - `train.py` — model training driver (the main training loop and loss definitions used by demos).
  - `utils.py` — miscellaneous utility functions (seeding, metrics, helpers).

- `scripts/` — Jupyter notebooks and small scripts demonstrating workflows and experiments. Notable notebooks:
  - `HLN_S1rna_S2adt.ipynb` — demo/integration for Human Lymph Node slices.
  - `Sim_S1rna_S3adt.ipynb` — simulation demo that reads synthetic RNA and ADT slices, preprocesses, runs the model and visualises results.

Quick usage notes
-----------------

- Environment: these notebooks expect a Python environment with scientific stack (examples: Python 3.8+, scanpy, muon, numpy, pandas, scipy, matplotlib, seaborn, torch). An R installation is also referenced by some notebooks (RHOME set in notebooks); if you use `mclust` via an R bridge, make sure R is installed and `mclust` is available.

- Where to start:
  1. Open the notebook `scripts/Sim_S1rna_S3adt.ipynb` to run the end-to-end simulation demo.
  2. `scripts/HLN_S1rna_S2adt.ipynb` demonstrates a real-sample analysis for Human Lymph Node.
  3. The `model/` package contains the functions invoked by these notebooks (preprocessing, adjacency construction, training, utilities).

- File naming and results:
  - Notebooks commonly write final h5ad results to the project's `results` directory (e.g. `rna_adata.write_h5ad(result_path + "/Sim_S1rna_S3adt_DIME_S1.h5ad")`). Adjust `result_path` in the notebook if you want outputs in another location.

- Dataset: https://zenodo.org/records/17660964

Extending / modifying
---------------------

- To add a new dataset, place the `.h5ad` files under `data/<dataset_name>/` and update the notebook paths.
- If you change preprocessing or model code, update the `model/` modules and rerun the notebooks. The code is modular so notebooks import the preprocessing and training helpers from `model`.

Contact
-------

If you need help running the notebooks or want additional visualizations (e.g. spatial overlays, marker plots, or per-cluster reports), open an issue or message the maintainer of this workspace with the notebook output and any errors you encounter.

License
-------

Refer to the root-level LICENSE files in sibling repositories or the original DIME project for license information; this repository snapshot inherits the upstream licensing terms.

---
Generated: automated README summarising the `DIME_repo` folder layout and usage.
test change

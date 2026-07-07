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
  - `HT_S1rna_S2adt.ipynb` — demo/integration for Human Tonsil slices.
  - `MB_S1rna_S2atac.ipynb` — demo/integration for Mouse Brain slices.
  - `Sim_S1rna_S3adt.ipynb` — simulation demo that reads synthetic RNA and ADT slices, preprocesses, runs the model and visualises results.

- `plot/` — Jupyter notebooks and small scripts for generating plots and visualizing results from different workflows and experiments.
  - `HLN.ipynb` — plotting and visualization for Human Lymph Node slices.
  - `HT.ipynb` — plotting and visualization for Human Tonsil slices.
  - `MB.ipynb` — plotting and visualization for Mouse Brain slices.
  - `Sim.ipynb` — simulation plotting demo that visualizes results from synthetic RNA and ADT slices.


Quick usage notes
-----------------

- Environment: these notebooks expect a Python environment with scientific stack (examples: Python 3.8+, scanpy, muon, numpy, pandas, scipy, matplotlib, seaborn, torch). An R installation is also referenced by some notebooks (RHOME set in notebooks); if you use `mclust` via an R bridge, make sure R is installed and `mclust` is available.

- Where to start:
  1. Open the notebook `scripts/Sim_S1rna_S3adt.ipynb` to run the end-to-end simulation demo.
  2. `scripts/HLN_S1rna_S2adt.ipynb` demonstrates a real-sample analysis for Human Lymph Node.
  3. The `model/` package contains the functions invoked by these notebooks (preprocessing, adjacency construction, training, utilities).

- File naming and results:
  - Notebooks commonly write final h5ad results to the project's `results` directory (e.g. `rna_adata.write_h5ad(result_path + "/Sim_S1rna_S3adt_DIME_S1.h5ad")`). Adjust `result_path` in the notebook if you want outputs in another location.

- Dataset: [https://zenodo.org/records/17660964](https://zenodo.org/records/21241220)

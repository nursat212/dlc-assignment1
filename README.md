# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Binary intrusion detection on CIC-IDS2017 (`BENIGN` = 0, any attack = 1) with a leakage-free pipeline,
two classical baselines, a PyTorch MLP and a deliberately leaky pipeline for comparison.

## Data

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   (folder `CIC-IDS-2017/CSVs`) and put them in `data/`.
2. Check the archive: `md5sum MachineLearningCSV.zip` (Windows: `certutil -hashfile MachineLearningCSV.zip MD5`).
   Expected: `4f83860afbf29cac8163854095bf6cf7`.
3. Unzip in `data/`. The notebooks expect the eight CSV files in `data/MachineLearningCVE/`.

The dataset and everything derived from it (`data/`) are **not** in the repository (see `.gitignore`).
No reduction of the data was needed: the full archive is used.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

Python 3.10 or newer. A CPU is enough; no GPU is used. With Anaconda, only PyTorch has to be added:
`python -m pip install torch`.

## Run order

Run the notebooks from the repository root, top to bottom, in this order
(each one reads files written by the previous ones):

| Notebook | Task | Writes | Run time* |
|---|---|---|---|
| `01_audit.ipynb` | 1. Data audit | `results/audit_table.csv`, `figures/fig1_*` | ~0.5 min |
| `02_prep_splits.ipynb` | 2. Cleaning, splits, preprocessing | `data/processed/*`, `results/split_manifest.npz`, `models/preprocess.joblib` | ~1 min |
| `03_baselines.ipynb` | 3. Logistic regression, HistGradientBoosting | `models/LogReg.joblib`, `models/HistGB.joblib`, `results/tuning_*.csv` | ~6 min |
| `04_mlp.ipynb` | 4. MLP (3 seeds) | `src/dlc_mlp.py`, `models/mlp_seed*.pt`, `figures/fig2_*` | ~16 min |
| `05_evaluation.ipynb` | 5. Test-set evaluation, error analysis | `results/test_*.csv`, `figures/fig3_*` | ~0.5 min |
| `06_leakage.ipynb` | 6. Naive (leaky) vs clean pipeline | `results/leakage_experiment.json` | ~2 min |

\*Total about 30 minutes on the hardware below. Close each notebook (or restart its kernel) before starting the next one to free memory.

Command-line alternative:
```bash
for nb in 01_audit 02_prep_splits 03_baselines 04_mlp 05_evaluation 06_leakage; do
  jupyter nbconvert --to notebook --execute --inplace $nb.ipynb
done
```

## Seeds

* Data split, NumPy, scikit-learn: `SEED = 42` (`src/dlc_data.py`).
* MLP: seeds 42, 43, 44 (`torch.manual_seed`, `np.random.seed`, and a seeded `torch.Generator` for shuffling).

## Hardware used

Notebooks were executed on: Windows, AMD Ryzen 5 5600H (6 cores, 12 threads), no GPU,
Anaconda Python 3.14.6 in VS Code (Jupyter extension), the package versions in `requirements.txt`.
Times in the notebooks and the report refer to this machine.

## Split manifest

`results/split_manifest.npz` contains, for each split (`train`, `val`, `test`):
* `<split>_raw_index`: row position in the raw data after concatenating the eight files in the order of
  `DAY_NAMES` in `src/dlc_data.py` (0-based, header excluded);
* `<split>_hash`: `pd.util.hash_pandas_object` hash of the cleaned feature vector.

```python
import numpy as np
m = np.load("results/split_manifest.npz")
train_rows = m["train_raw_index"]
```

## Repository structure

```
01_audit.ipynb ... 06_leakage.ipynb   notebooks, executed with outputs
src/dlc_data.py                        loading and data-independent helpers
src/dlc_mlp.py                         MLP model and training loop (written by 04_mlp.ipynb)
results/                               tables, manifest, metrics (JSON/CSV)
figures/                               figures used in the report
models/                                trained models and the fitted preprocessing pipeline
data/                                  dataset and processed arrays (not in Git)
```

## Report

`report/` contains the LaTeX source of the report (IEEE conference template, `main.tex`), the figures and the
Appendix A screenshots. Upload `report/` as a project to Overleaf and compile to get the PDF.

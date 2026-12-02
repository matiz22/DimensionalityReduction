# Dimensionality Reduction

[🇬🇧 English](README.md) | [🇵🇱 Polski](README.pl.md)

An exploratory study of **dimensionality reduction (PCA and Kernel PCA)** applied to the [CDC Diabetes Health Indicators dataset](https://archive.ics.uci.edu/dataset/891/cdc-diabetes-health-indicators) (UCI ML Repository, id 891). The notebook measures how reducing the number of features affects **classification accuracy** and **training time** of a logistic regression baseline.

## What's inside

The whole project lives in [`main.ipynb`](main.ipynb), which is organized into the following stages:

1. **Data loading** — fetches the dataset via `ucimlrepo.fetch_ucirepo(id=891)` and caches it to CSV files (see [Data](#data)); subsequent runs work offline.
2. **EDA** — variable description table, distribution plots for random features (bar for binary, histogram for continuous) and a full correlation matrix heatmap.
3. **Target exploration** — `Diabetes_binary` class distribution and feature–target correlations.
4. **Baseline model** — `StandardScaler → LogisticRegression(class_weight="balanced")` pipeline, 70/30 train/test split (`RANDOM_STATE = 42`), 5-fold cross-validation, training time, raw and normalized confusion matrices.
5. **PCA analysis** — scree plot and cumulative explained variance with thresholds `n_90`, `n_95`, `n_99`.
6. **PCA experiments** — grid over `n_components = [2, 5, 10, n_90, n_95, n_99]`: test/train accuracy, CV mean ± std, training time and `overfit_gap`, summarized in a comparison table; plus a 2-component scatter plot colored by class.
7. **Kernel PCA (RBF)** — grid over `n_components = [2, 5, 10]` × `gamma = [0.001, 0.01, 0.1]`, with the same metrics in `kpca_results_df`.

Memory is managed between runs with `gc.collect()`.

## Dataset

| File | Contents |
|---|---|
| `cdc_diabetes_X.csv` | 253,680 samples × 21 health features (binary/ordinal: `HighBP`, `HighChol`, `BMI`, `Smoker`, `Age`, `Income`, …) |
| `cdc_diabetes_y.csv` | binary target `Diabetes_binary` (0 = no diabetes, 1 = prediabetes/diabetes) |
| `cdc_diabetes_variables.csv` | UCI variable metadata (name, role, type, description) |

The CSVs are generated automatically on the first notebook run (they are git-ignored, ~34 MB total), so nothing has to be committed manually. If they are missing, the notebook re-downloads the dataset from UCI.

## Requirements

- Python **>= 3.14**
- [uv](https://docs.astral.sh/uv/) package manager
- Dependencies (managed in [`pyproject.toml`](pyproject.toml)): `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `ucimlrepo`, `ipykernel`, `notebook`

## Getting started

```bash
# 1. Create the virtual environment and install dependencies
uv sync

# 2. Launch Jupyter
uv run jupyter notebook

# 3. Open main.ipynb and run all cells top-to-bottom
```

On first run the notebook downloads the dataset from UCI and caches it to the CSV files listed above.

## Results

Numbers from the executed notebook run:

**Baseline (all 21 features)**

| Metric | Value |
|---|---|
| Test accuracy | **73.10%** |
| Train accuracy | 73.20% (overfit gap 0.10%) |
| 5-fold CV | 0.7319 ± 0.0013 |
| Training time | ~0.11 s |

**PCA — explained variance**

The variance is spread almost evenly across the 21 components (the first component explains only ~16.7%), which is typical for a dataset of mostly binary/ordinal features. To capture:

- 90% of variance → **17 components**
- 95% of variance → **19 components**
- 99% of variance → **all 21 components**

**PCA experiments (LogisticRegression pipeline)**

| n_components | Train acc | Test acc | CV | Time |
|---|---|---|---|---|
| 2 | 0.7312 | **0.7319** | 0.7311 ± 0.0019 | 0.07 s |
| baseline (21) | 0.7320 | 0.7310 | 0.7319 ± 0.0013 | 0.11 s |

**Key takeaways**

- Accuracy is essentially **flat at ~73%** regardless of dimensionality: reducing from 21 to just **2 components loses no test accuracy** and cuts training time by ~35%.
- The linear model saturates around ~73% on this dataset, so feature compression only pays off in speed, not quality.
- Because the variance is not concentrated in a few components, PCA works as a *visualization/denoising* tool here rather than as strong compression (90% variance still requires 17 of 21 components).

> **Note:** in the committed run the PCA experiment loop stopped after `n_components=2` due to a `NameError` (`del pipeline` refers to a variable that was renamed to `pipeline_pca`), and the Kernel PCA grid in the last section was not executed. Re-run the notebook (after fixing the `del` line) to obtain the full `results_df` and `kpca_results_df` tables.
## Project structure

```
DimensionalityReduction/
├── main.ipynb                     # the entire analysis (38 cells, with outputs)
├── pyproject.toml                 # uv project metadata + dependencies
├── uv.lock                        # lockfile
├── cdc_diabetes_X.csv             # features (253,680 × 21)
├── cdc_diabetes_y.csv             # target
└── cdc_diabetes_variables.csv     # variable metadata
```

## Author

[matiz22](https://github.com/matiz22)

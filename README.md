# Dimensionality Reduction

[+🇬🇧 English](README.md) | [🇵🇱 Polski](README.pl.md)

An exploratory study of **dimensionality reduction (PCA, Kernel PCA, Factor Analysis)** applied to the [Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (UCI ML Repository, id 17). The notebook measures how reducing the 30 real-valued features affects **classification accuracy** and **training time** of a logistic regression baseline.

## What's inside

The whole project lives in [`breast_cancer.ipynb`](breast_cancer.ipynb), organized into the following stages:

1. **Data loading** → fetches the dataset via `ucimlrepo.fetch_ucirepo(id=17)` and caches it as pickle files in `data/`; subsequent runs work offline.
2. **EDA** → feature statistics, distribution plots, target (`Diagnosis`: B/M) distribution and a full correlation matrix (with radius/perimeter/area pairs correlated at ~0.99).
3. **Baseline model** → `StandardScaler → LogisticRegression` pipeline, 70/30 train/test split (`RANDOM_STATE = 42`), 5-fold cross-validation, training time and a classification report.
4. **PCA component analysis** → scree plot and cumulative explained variance (90% → 7 components, 95% → 10, 99% → 17).
5. **PCA experiments** → fixed component counts (2, 5, 10) and variance thresholds (90%, 95%, 99%): train/test accuracy, CV mean ± std and training time, plus a 2-component scatter plot.
6. **Kernel PCA** → two kernels compared on a grid: RBF (`n_components` 2/5/10 × `gamma` 0.001/0.01/0.1) and Polynomial (degrees 2/3).
7. **Factor Analysis** → 2/5/10 factors, with an interpretation of the loadings (Factor 1 = nucleus size, Factor 2 = shape complexity).
8. **Final comparison** → one table ranking all methods by test accuracy, comparative visualizations and a trade-off analysis.

## Dataset

| | |
|---|---|
| Source | UCI ML Repository, id 17 |
| Size | 569 samples × 30 features |
| Features | continuous measurements of cell nuclei from digitized images: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension` — each in 3 variants (mean / standard error / worst, suffixed `1`/`2`/`3`) |
| Target | `Diagnosis`: `B` = benign (357 samples), `M` = malignant (212 samples) |

On the first run the notebook downloads the dataset from UCI (via `ucimlrepo`) and caches it to `data/breast_cancer_X.pkl`, `data/breast_cancer_y.pkl` and a metadata file. The `data/` directory is git-ignored.

## Requirements

- Python **>= 3.14**
- [uv](https://docs.astral.sh/uv/) package manager
- Dependencies (managed in [`pyproject.toml`](pyproject.toml)): `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `ucimlrepo`, `ipykernel`, `notebook`

## Getting started

```bash
# 1. Create the virtual environment and install dependencies
uv sync

# 2. Launch Jupyter
uv run jupyter notebook

# 3. Open breast_cancer.ipynb and run all cells top-to-bottom
```

## Results

Numbers from the executed notebook run:

**Baseline (all 30 features)**

| Metric | Value |
|---|---|
| Test accuracy | **98.25%** |
| Train accuracy | 98.74% |
| 5-fold CV | 0.9748 ± 0.0277 |
| Training time | ~0.005 s |

**PCA experiments (LogisticRegression pipeline)**

| n_components | Test acc | CV | Time |
|---|---|---|---|
| 2 | 0.9766 | 0.9422 ± 0.0200 | 0.005 s |
| 5 | 0.9883 | 0.9648 ± 0.0188 | 0.004 s |
| 10 | **0.9942** | 0.9648 ± 0.0332 | 0.004 s |
| 7 (90% var) | 0.9883 | 0.9648 ± 0.0485 | 0.004 s |
| 10 (95% var) | **0.9942** | 0.9648 ± 0.0332 | 0.004 s |
| 17 (99% var) | 0.9883 | 0.9748 ± 0.0277 | 0.005 s |

**Other reduction methods (best configurations)**

| Method | Best config | Test acc | Time |
|---|---|---|---|
| Kernel PCA (RBF) | n=5, gamma=0.01 | 0.9591 | ~0.03 s |
| Kernel PCA (Poly) | n=5, deg=2, gamma=0.01 | 0.9591 | ~0.04 s |
| Factor Analysis | n=5 | 0.9708 | ~0.7 s |

**Key takeaways**

- **PCA with 10 components beats the full-feature baseline** (99.42% vs 98.25% test accuracy) while cutting the feature space 30 → 10 and training ~1.6× faster.
- The two classes are already well separated in a 2-component PCA plot, yet 2 components lose accuracy (97.66%) — 5–10 components are the sweet spot.
- Because size features (`radius`, `perimeter`, `area`) are almost perfectly correlated (~0.99), the effective dimensionality of the data is much lower than 30, which is why PCA compresses so well here.
- Nonlinear methods (Kernel PCA) and Factor Analysis **underperform linear PCA** on this dataset while being 10–300× slower to train.

## Project structure

```
DimensionalityReduction/
+-- breast_cancer.ipynb            # the entire analysis (executed, with outputs)
+-- pyproject.toml                 # uv project metadata + dependencies
+-- uv.lock                        # lockfile
+-- data/                          # git-ignored pickle cache created on first run
```

## Author

[matiz22](https://github.com/matiz22)
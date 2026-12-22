# Decision Tree from Scratch with NumPy

A small, readable implementation of a binary decision tree classifier built from scratch with NumPy. The project trains the model on the bundled Adult income dataset, selects `max_depth` with cross-validation on the training data, evaluates the selected model once on a held-out test set, and can generate Matplotlib charts.

## Features

- Entropy and Gini impurity criteria
- Exact, deterministic split search: every midpoint between consecutive distinct feature values is evaluated using sorted cumulative class counts
- `max_depth`, `min_samples_split` and `min_samples_leaf` constraints
- Integer encoding for categorical Adult dataset features
- NumPy implementations of the train/test split, stratified K-fold cross-validation and evaluation metrics
- A JSON metrics file for every run (dataset hash, protocol, per-fold CV scores, test metrics)
- Optional charts for class balance, feature importance, confusion matrix, validation curve and tree structure
- Tests that compare the tree with scikit-learn, plus GitHub Actions CI

## Results

All numbers below come from [`docs/results/metrics.json`](docs/results/metrics.json), produced by the command in [Reproduce the results](#reproduce-the-results).

**Protocol.** The 48,842 rows are split once into 34,190 training rows and 14,652 test rows (seeded random permutation, `random_state=42`). A random sample of 5,000 training rows is used for model selection and fitting. `max_depth` is chosen from {2, 4, 6, 8, 10, 12} by stratified 5-fold cross-validation on those training rows only (`criterion="entropy"`, `min_samples_split=20`, `min_samples_leaf=5`). The selected model is then refit on the 5,000 rows and evaluated on the test set once.

| `max_depth` | Mean CV accuracy | Std | Mean training-fold accuracy |
| ---: | ---: | ---: | ---: |
| 2 | 0.8004 | 0.0076 | 0.8055 |
| 4 | 0.8414 | 0.0114 | 0.8456 |
| 6 | 0.8458 | 0.0106 | 0.8545 |
| **8** | **0.8476** | 0.0066 | 0.8648 |
| 10 | 0.8384 | 0.0074 | 0.8731 |
| 12 | 0.8320 | 0.0035 | 0.8854 |

Std is the standard deviation of the five fold accuracies (population form, `ddof=0`). Depths 6 and 8 differ by 0.0018, less than one standard deviation, so the data do not clearly separate them; the selection rule takes the highest mean.

Cross-validation selects `max_depth=8` (78 leaves). Single test-set evaluation of that model:

| Metric | `<=50K` (class 0) | `>50K` (class 1) |
| --- | ---: | ---: |
| Precision | 0.8664 | 0.7452 |
| Recall | 0.9409 | 0.5436 |
| F1-score | 0.9021 | 0.6286 |
| Support | 11,118 | 3,534 |

Test accuracy is **0.8451**, compared with 0.7588 for always predicting the majority class. Recall on the `>50K` class is the weak point: 1,613 of its 3,534 test rows are predicted as `<=50K`.

Earlier versions of this project chose `max_depth` by test-set accuracy, which made the test set act as a validation set; the "best tuned" accuracy that procedure printed (0.8465) was therefore optimistic. The numbers above replace it.

| Validation curve | Confusion matrix |
| --- | --- |
| ![Training and cross-validation accuracy by depth](docs/images/learning_curve.png) | ![Confusion matrix](docs/images/confusion_matrix.png) |

| Feature importance | Tree structure (separate depth-3 tree) |
| --- | --- |
| ![Feature importance](docs/images/feature_importance.png) | ![Decision tree visualization](docs/images/decision_tree_viz.png) |

The tree picture is not the selected model. It shows a separate tree with `max_depth=3` and `min_samples_split=50`, fitted on 2,000 of the training rows so that it stays readable.

## How correctness is verified

The test suite (`tests/`) checks the implementation rather than only running it:

- **Parity with scikit-learn** (`tests/test_sklearn_parity.py`). Features are cast to float32 first, as scikit-learn does internally.
  - On the breast cancer dataset the root split (feature, threshold and impurity decrease) matches `DecisionTreeClassifier` exactly for entropy and Gini.
  - On synthetic continuous data without tied splits, predictions, depth and number of leaves are identical for five scikit-learn seeds.
  - On breast cancer, where several splits can have exactly the same gain, held-out predictions must agree on at least 95% of rows for every scikit-learn seed and on at least 99% for the closest seed. The differences come only from tie-breaking: this implementation keeps the lowest feature index, while scikit-learn visits features in a random order.
- **Split search optimality.** The vectorised search returns the same best gain as a brute-force loop over every midpoint.
- **Determinism.** The fitted tree is identical for any `random_state`.
- **No test-set leakage in model selection.** The selection step never receives test rows, and flipping every test label leaves the selected depth unchanged.
- **Contracts.** Invalid parameters, prediction before `fit`, feature-count mismatches and NaN or infinite inputs raise clear errors.
- **End to end.** The CLI runs on a synthetic dataset and writes the metrics file and plots.

CI runs ruff, the tests with coverage (minimum 90%) on Python 3.11 and 3.12, a CLI smoke test on the bundled dataset and `pip-audit` on the runtime dependencies.

## Project structure

```text
.
├── data/
│   └── adult11.csv          # Input dataset used by the example
├── docs/
│   ├── images/              # Charts produced by the documented run
│   └── results/metrics.json # Metrics produced by the documented run
├── decision_tree/
│   ├── cli.py               # Command-line interface
│   ├── config.py            # Experiment defaults (single source for the CLI)
│   ├── data.py              # Loading and preprocessing
│   ├── experiment.py        # Split, model selection, single test evaluation, reporting
│   ├── metrics.py           # NumPy evaluation helpers
│   ├── model.py             # DecisionTreeNumPy implementation
│   ├── model_selection.py   # Stratified K-fold and grid search (training data only)
│   └── plotting.py          # Matplotlib visualizations
├── tests/                   # Unit, parity and end-to-end tests
├── main.py                  # Backward-compatible script entry point
└── pyproject.toml           # Dependencies, packaging, and tooling
```

Generated charts and metrics are written to `outputs/` by default, which is ignored by Git.

## Setup

Python 3.10 or newer is required (CI tests 3.11 and 3.12). Create a virtual environment and install the project in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

The included CSV is used by default. Another compatible file must contain 14 feature columns followed by a `salary` target column with `<=50K` and `>50K` labels.

## Run the experiment

From the repository root:

```bash
python -m decision_tree
```

The original `python main.py` entry point remains available, and an installed environment also provides the `decision-tree` command.

Useful options:

```bash
python -m decision_tree \
  --sample-size 5000 \
  --tuning-depths 2 4 6 8 10 12 \
  --cv-folds 5 \
  --criterion entropy \
  --output-dir outputs \
  --metrics-path outputs/metrics.json
```

- `--no-plots` skips the charts for a faster headless run.
- `--no-tuning --max-depth 8` skips cross-validation and trains with a fixed depth.
- The `DATA_PATH` and `OUTPUT_DIR` environment variables override the default data and output locations; the `--data-path` and `--output-dir` flags take precedence.

### Reproduce the results

```bash
python -m decision_tree --output-dir docs/images --metrics-path docs/results/metrics.json
```

The tree itself is deterministic. Timing values printed to the console vary between machines and are not stored in the metrics file.

## Test and lint

```bash
python -m pytest --cov=decision_tree
ruff check .
pre-commit install   # optional: run ruff and file checks before every commit
```

## Implementation notes and limitations

- Splits have the form `feature <= threshold`. Categorical columns are encoded as integers in alphabetical order before training, so the tree can only split them by that arbitrary order. The encoding uses no label information.
- Rows with a non-numeric value in a numeric column are dropped. The `?` placeholders in categorical columns are kept as their own category.
- The CSV contains 52 exact duplicate rows. 26 of the 14,652 test rows have an identical feature vector in the training partition; they are kept as in the source data and can change test accuracy by at most 0.18 percentage points.
- Only 5,000 of the 34,190 training rows are used by default to keep the run fast. Use `--sample-size 34190` to train on all of them.
- `random_state` on `DecisionTreeNumPy` is kept for backward compatibility; the split search no longer uses random numbers. `max_thresholds` (default `None`, meaning every threshold) can limit the search to evenly spaced candidates.
- There is no `predict_proba`. The tree is meant for learning and experimentation, not as a replacement for a production library.

## Dataset source and licence

`data/adult11.csv` is the Adult data set from the UCI Machine Learning Repository, extracted by Barry Becker from the 1994 US Census database:

Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

UCI distributes the data set under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) licence. This licence covers the data set only.

The CSV contains all 48,842 rows of the UCI files `adult.test` (16,281 rows, first) and `adult.data` (32,561 rows), in their original order, with four formatting changes: a header row was added, with the `sex` column named `gender` and the class column named `salary`; the space after each comma was removed; the trailing `.` of the `adult.test` labels was removed; and lines end with CRLF (Windows) instead of LF. This was checked against the UCI archive in December 2026.

## Authorship and AI assistance

The December 2026 revision (cross-validated model selection, deterministic exact split search, scikit-learn parity and contract tests, CI and dependency hardening, and README update) was implemented with an AI coding assistant (Claude); the commits carry a `Co-Authored-By` trailer.

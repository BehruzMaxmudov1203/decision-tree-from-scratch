# Decision Tree from Scratch with NumPy

A small, readable implementation of a binary decision tree classifier built from scratch with NumPy. The project trains the model on the included Adult income dataset, evaluates it, tunes `max_depth`, and can generate performance visualizations with Matplotlib.

## Features

- Entropy and Gini impurity criteria
- Greedy threshold search with configurable tree constraints
- Integer encoding for categorical Adult dataset features
- NumPy implementations of train/test splitting and evaluation metrics
- Reproducible training and tuning through an explicit random seed
- Optional charts for class balance, feature importance, confusion matrix, learning curve, and tree structure
- Unit tests and GitHub Actions CI

## Project structure

```text
.
├── data/
│   └── adult11.csv          # Input dataset used by the example
├── docs/
│   └── images/              # Example charts for the GitHub README
├── decision_tree/
│   ├── cli.py               # Command-line interface
│   ├── config.py            # Experiment defaults
│   ├── data.py              # Loading and preprocessing
│   ├── experiment.py        # End-to-end workflow
│   ├── metrics.py           # NumPy evaluation helpers
│   ├── model.py             # DecisionTreeNumPy implementation
│   └── plotting.py          # Matplotlib visualizations
├── tests/                   # Unit tests
├── main.py                  # Backward-compatible script entry point
├── pyproject.toml           # Dependencies, packaging, and tooling
└── .env.example             # Optional local path overrides
```

Generated charts are written to `outputs/`, which is intentionally ignored by Git.

## Example outputs

The repository includes a saved set of example visualizations in `docs/images/`.

| Model performance | Tree structure |
| --- | --- |
| ![Accuracy vs depth](docs/images/accuracy_vs_depth.png) | ![Decision tree visualization](docs/images/decision_tree_viz.png) |

| Feature importance | Confusion matrix |
| --- | --- |
| ![Feature importance](docs/images/feature_importance.png) | ![Confusion matrix](docs/images/confusion_matrix.png) |

## Setup

Python 3.10 or newer is required. Create a virtual environment and install the project in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

The included CSV is used by default. If you use another compatible Adult dataset, it must contain 14 feature columns followed by a `salary` target column with `<=50K` and `>50K` labels.

## Run the experiment

From the repository root:

```bash
python -m decision_tree
```

The original `python main.py` entry point remains available, and an installed environment also provides:

```bash
decision-tree --no-plots
```

Useful options include:

```bash
python -m decision_tree \
  --sample-size 5000 \
  --max-depth 8 \
  --criterion entropy \
  --output-dir outputs
```

Use `--no-plots` for a faster headless run. All generated files are disposable and excluded from publication by `.gitignore`.

To use local path overrides, copy `.env.example` to `.env`, export its values in your shell, or pass the equivalent CLI flags:

```bash
set -a && source .env && set +a
python -m decision_tree
```

## Test and lint

```bash
python -m pytest
ruff check .
```

The same checks run in GitHub Actions for Python 3.10–3.12.

## Implementation notes

The model uses binary splits of the form `feature <= threshold`. Categorical columns are encoded deterministically before training; this makes the implementation straightforward but does not give categorical values a learned ordering. The tree is intended for education and experimentation, not as a drop-in replacement for a production ML library.

The bundled dataset is used as a local example input. Review its licensing and provenance before redistributing it in another project or dataset collection.

"""End-to-end training, model selection, evaluation, and reporting workflow.

Evaluation protocol:

1. The data is split once into a training and a test partition.
2. Hyperparameters are selected with stratified K-fold cross-validation that
   only sees the training rows.
3. The selected model is refit on the training rows and evaluated on the test
   partition exactly once. Those test metrics are what gets reported.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig
from .data import FEATURE_NAMES, load_adult_data
from .metrics import (
    accuracy_score_numpy,
    classification_report_numpy,
    confusion_matrix_numpy,
    train_test_split_numpy,
)
from .model import DecisionTreeNumPy
from .model_selection import grid_search_cv
from .plotting import (
    plot_accuracy_comparison,
    plot_all_metrics,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_learning_curve,
    plot_tree_viz,
)


@dataclass
class ExperimentResult:
    """Useful outputs from one experiment run.

    ``tuning_results`` holds one cross-validation summary per candidate depth
    (empty when tuning is disabled). ``best_result`` describes the selected
    model; its ``test_acc`` is the single test-set evaluation.
    """

    model: DecisionTreeNumPy
    report: dict[str, object]
    confusion_matrix: np.ndarray
    tuning_results: list[dict[str, float | int]]
    best_result: dict[str, float | int]
    metrics: dict[str, Any] = field(default_factory=dict)


def _sample_training_data(
    X: np.ndarray,
    y: np.ndarray,
    sample_size: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if sample_size >= len(X):
        return X, y
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(X), sample_size, replace=False)
    return X[indices], y[indices]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version() -> str:
    try:
        return metadata.version("decision-tree-from-scratch")
    except metadata.PackageNotFoundError:
        return "unknown"


def _rounded(value: Any, digits: int = 6) -> Any:
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: _rounded(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item, digits) for item in value]
    return value


def _write_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_rounded(metrics), indent=2) + "\n", encoding="utf-8")


def _section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    """Run the full workflow, write ``metrics.json`` and optionally save plots."""

    print("=" * 70)
    print("DECISION TREE — NUMPY FROM SCRATCH")
    print("Adult Income Dataset — Full Evaluation")
    print("=" * 70)

    X, y, _ = load_adult_data(config.data_path)
    X_train, X_test, y_train, y_test = train_test_split_numpy(
        X, y, test_size=config.test_size, random_state=config.random_state
    )
    X_fit, y_fit = _sample_training_data(
        X_train, y_train, config.sample_size, config.random_state + 1
    )
    print(f"\nTrain samples: {len(X_train)} ({len(X_fit)} used for model selection and fitting)")
    print(f"Test samples:  {len(X_test)} (evaluated once, after model selection)")

    if config.make_plots:
        plot_class_distribution(y_fit, y_test, config.output_dir / "class_distribution.png")

    fixed_params = {
        "min_samples_split": config.min_samples_split,
        "min_samples_leaf": config.min_samples_leaf,
        "criterion": config.criterion,
    }

    _section("MODEL SELECTION (training data only)")
    cv_results: list[dict[str, Any]] = []
    if config.tune:
        selected_params, cv_results = grid_search_cv(
            X_fit,
            y_fit,
            {"max_depth": list(config.tuning_depths)},
            base_params=fixed_params,
            n_splits=config.cv_folds,
            random_state=config.random_state,
        )
        print(f"Stratified {config.cv_folds}-fold cross-validation over max_depth:")
        for result in cv_results:
            print(
                f"max_depth={result['params']['max_depth']}: "
                f"cv_accuracy={result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}, "
                f"train_accuracy={result['mean_train_accuracy']:.4f}"
            )
        print(f"Selected max_depth={selected_params['max_depth']} (highest mean CV accuracy)")
    else:
        selected_params = {"max_depth": config.max_depth}
        print(f"Tuning disabled; using max_depth={config.max_depth}")

    _section("TRAINING THE SELECTED MODEL")
    model = DecisionTreeNumPy(**fixed_params, **selected_params)
    start_time = time.perf_counter()
    model.fit(X_fit, y_fit)
    training_time = time.perf_counter() - start_time
    train_accuracy = accuracy_score_numpy(y_fit, model.predict(X_fit))
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Tree depth: {model.get_depth()} | Leaves: {model.get_n_leaves()}")

    _section("TEST SET EVALUATION (single use)")
    start_time = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start_time
    report = classification_report_numpy(y_test, y_pred)
    matrix = confusion_matrix_numpy(y_test, y_pred)
    accuracy = float(report["accuracy"])
    labels, counts = np.unique(y_fit, return_counts=True)
    majority_class = labels[np.argmax(counts)]
    baseline_accuracy = accuracy_score_numpy(y_test, np.full(len(y_test), majority_class))
    print(f"Prediction time: {prediction_time:.2f} seconds")
    print(f"Accuracy: {accuracy:.4f} (majority-class baseline: {baseline_accuracy:.4f})")
    for class_name, values in report.items():
        if class_name != "accuracy":
            class_metrics = values
            assert isinstance(class_metrics, dict)
            print(
                f"{class_name}: precision={class_metrics['precision']:.4f}, "
                f"recall={class_metrics['recall']:.4f}, f1={class_metrics['f1-score']:.4f}, "
                f"support={class_metrics['support']}"
            )

    assert model.feature_importances_ is not None
    importance_indices = np.argsort(model.feature_importances_)[::-1]
    print("\nTop feature importances:")
    for rank, index in enumerate(importance_indices[:10], start=1):
        print(f"{rank:2d}. {FEATURE_NAMES[index]:20s}: {model.feature_importances_[index]:.4f}")

    tuning_results: list[dict[str, float | int]] = [
        {
            "max_depth": result["params"]["max_depth"],
            "mean_cv_accuracy": result["mean_accuracy"],
            "std_cv_accuracy": result["std_accuracy"],
            "mean_train_accuracy": result["mean_train_accuracy"],
        }
        for result in cv_results
    ]
    selected_cv = next(
        (result for result in tuning_results if result["max_depth"] == selected_params["max_depth"]),
        None,
    )
    best_result: dict[str, float | int] = {
        "max_depth": selected_params["max_depth"],
        "actual_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_acc": train_accuracy,
        "test_acc": accuracy,
        "train_time": model.training_time,
    }
    if selected_cv is not None:
        best_result["mean_cv_accuracy"] = selected_cv["mean_cv_accuracy"]

    if config.make_plots:
        output_dir = config.output_dir
        plot_feature_importance(
            FEATURE_NAMES,
            model.feature_importances_,
            output_path=output_dir / "feature_importance.png",
        )
        plot_confusion_matrix(y_test, y_pred, output_path=output_dir / "confusion_matrix.png")
        if tuning_results:
            depths = [int(result["max_depth"]) for result in tuning_results]
            cv_means = [float(result["mean_cv_accuracy"]) for result in tuning_results]
            plot_accuracy_comparison(
                depths,
                cv_means,
                output_dir / "accuracy_vs_depth.png",
                label=f"Mean {config.cv_folds}-fold CV accuracy (training data)",
            )
            plot_learning_curve(
                depths,
                [float(result["mean_train_accuracy"]) for result in tuning_results],
                cv_means,
                output_dir / "learning_curve.png",
                validation_label=f"Mean {config.cv_folds}-fold CV accuracy",
            )
        plot_all_metrics(
            {
                "train_acc": train_accuracy,
                "test_acc": accuracy,
                "precision_0": float(report["Class 0"]["precision"]),
                "precision_1": float(report["Class 1"]["precision"]),
                "recall_0": float(report["Class 0"]["recall"]),
                "recall_1": float(report["Class 1"]["recall"]),
                "f1_0": float(report["Class 0"]["f1-score"]),
                "f1_1": float(report["Class 1"]["f1-score"]),
            },
            output_dir / "all_metrics.png",
        )

        small_X, small_y = _sample_training_data(
            X_fit,
            y_fit,
            min(2_000, len(X_fit)),
            config.random_state + 3,
        )
        small_model = DecisionTreeNumPy(
            max_depth=3,
            min_samples_split=50,
            criterion=config.criterion,
        ).fit(small_X, small_y)
        small_model.print_tree(feature_names=FEATURE_NAMES)
        plot_tree_viz(small_model.tree, feature_names=FEATURE_NAMES, output_path=output_dir / "decision_tree_viz.png")

    metrics: dict[str, Any] = {
        "package_version": _package_version(),
        "dataset": {
            "file": Path(config.data_path).name,
            "sha256": _file_sha256(Path(config.data_path)),
            "rows_after_cleaning": int(len(X)),
            "features": int(X.shape[1]),
            "positive_rate": float(np.mean(y == 1)),
        },
        "protocol": {
            "split": "seeded random permutation",
            "test_size": config.test_size,
            "random_state": config.random_state,
            "train_rows": int(len(X_train)),
            "train_rows_used": int(len(X_fit)),
            "test_rows": int(len(X_test)),
            "model_selection": (
                f"stratified {config.cv_folds}-fold cross-validation on the training rows only, "
                "scored by accuracy; ties keep the smaller max_depth"
                if config.tune
                else "disabled (max_depth fixed by configuration)"
            ),
            "test_set_usage": "evaluated once, after model selection",
        },
        "fixed_params": fixed_params,
        "cv_results": [
            {
                "max_depth": result["params"]["max_depth"],
                "fold_accuracies": result["fold_accuracies"],
                "mean_accuracy": result["mean_accuracy"],
                "std_accuracy": result["std_accuracy"],
                "mean_train_accuracy": result["mean_train_accuracy"],
            }
            for result in cv_results
        ],
        "selected_params": selected_params,
        "final_model": {
            "depth": model.get_depth(),
            "n_leaves": model.get_n_leaves(),
            "train_accuracy": train_accuracy,
        },
        "test_metrics": {
            "accuracy": accuracy,
            "majority_class_baseline_accuracy": baseline_accuracy,
            "per_class": {
                name: values for name, values in report.items() if name != "accuracy"
            },
            "confusion_matrix": matrix.tolist(),
        },
        "feature_importances": {
            FEATURE_NAMES[index]: float(model.feature_importances_[index]) for index in importance_indices
        },
    }
    metrics_path = config.resolved_metrics_path
    _write_metrics(metrics, metrics_path)

    print("\nSelected model:")
    print(
        f"max_depth={best_result['max_depth']}, actual_depth={best_result['actual_depth']}, "
        f"leaves={best_result['n_leaves']}, test_accuracy={float(best_result['test_acc']):.4f}"
    )
    print(f"Metrics written to {metrics_path}")
    if config.make_plots:
        print(f"Visualizations saved to {Path(config.output_dir).resolve()}")

    return ExperimentResult(model, report, matrix, tuning_results, best_result, metrics)

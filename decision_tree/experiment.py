"""End-to-end training, evaluation, tuning, and reporting workflow."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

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
    """Useful outputs from one experiment run."""

    model: DecisionTreeNumPy
    report: dict[str, object]
    confusion_matrix: np.ndarray
    tuning_results: list[dict[str, float | int]]
    best_result: dict[str, float | int]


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


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    """Run the full workflow and optionally save all visualizations."""

    print("=" * 70)
    print("DECISION TREE — NUMPY FROM SCRATCH")
    print("Adult Income Dataset — Full Evaluation")
    print("=" * 70)

    X, y, _ = load_adult_data(config.data_path)
    X_train, X_test, y_train, y_test = train_test_split_numpy(
        X, y, test_size=config.test_size, random_state=config.random_state
    )
    X_train_sample, y_train_sample = _sample_training_data(
        X_train, y_train, config.sample_size, config.random_state + 1
    )
    print(f"\nTrain samples: {len(X_train)} ({len(X_train_sample)} used for fitting)")
    print(f"Test samples:  {len(X_test)}")

    if config.make_plots:
        plot_class_distribution(y_train_sample, y_test, config.output_dir / "class_distribution.png")

    print("\n" + "=" * 70)
    print("TRAINING THE MODEL")
    print("=" * 70)
    model = DecisionTreeNumPy(
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split,
        min_samples_leaf=config.min_samples_leaf,
        criterion=config.criterion,
        random_state=config.random_state,
    )
    start_time = time.perf_counter()
    model.fit(X_train_sample, y_train_sample)
    training_time = time.perf_counter() - start_time
    print(f"Training time: {training_time:.2f} seconds")

    start_time = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start_time
    report = classification_report_numpy(y_test, y_pred)
    matrix = confusion_matrix_numpy(y_test, y_pred)
    accuracy = float(report["accuracy"])
    print(f"Prediction time: {prediction_time:.2f} seconds")
    print(f"Accuracy: {accuracy:.4f}")
    for class_name, values in report.items():
        if class_name != "accuracy":
            metrics = values
            assert isinstance(metrics, dict)
            print(
                f"{class_name}: precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, f1={metrics['f1-score']:.4f}, "
                f"support={metrics['support']}"
            )
    print(f"Tree depth: {model.get_depth()} | Leaves: {model.get_n_leaves()}")

    assert model.feature_importances_ is not None
    importance_indices = np.argsort(model.feature_importances_)[::-1]
    print("\nTop feature importances:")
    for rank, index in enumerate(importance_indices[:10], start=1):
        print(f"{rank:2d}. {FEATURE_NAMES[index]:20s}: {model.feature_importances_[index]:.4f}")

    if config.make_plots:
        output_dir = config.output_dir
        plot_feature_importance(
            FEATURE_NAMES,
            model.feature_importances_,
            output_path=output_dir / "feature_importance.png",
        )
        plot_confusion_matrix(y_test, y_pred, output_path=output_dir / "confusion_matrix.png")

    print("\n" + "=" * 70)
    print("PARAMETER TUNING")
    print("=" * 70)
    tuning_results: list[dict[str, float | int]] = []
    train_accuracies: list[float] = []
    test_accuracies: list[float] = []
    for depth in config.tuning_depths:
        tuning_X, tuning_y = _sample_training_data(
            X_train_sample,
            y_train_sample,
            min(3_000, len(X_train_sample)),
            config.random_state + depth,
        )
        tuned_model = DecisionTreeNumPy(
            max_depth=depth,
            min_samples_split=config.min_samples_split,
            min_samples_leaf=config.min_samples_leaf,
            criterion=config.criterion,
            random_state=config.random_state + depth,
        ).fit(tuning_X, tuning_y)
        train_accuracy = accuracy_score_numpy(tuning_y, tuned_model.predict(tuning_X))
        test_accuracy = accuracy_score_numpy(y_test, tuned_model.predict(X_test))
        train_accuracies.append(train_accuracy)
        test_accuracies.append(test_accuracy)
        result = {
            "max_depth": depth,
            "actual_depth": tuned_model.get_depth(),
            "n_leaves": tuned_model.get_n_leaves(),
            "train_acc": train_accuracy,
            "test_acc": test_accuracy,
            "train_time": tuned_model.training_time,
        }
        tuning_results.append(result)
        print(f"max_depth={depth}: train={train_accuracy:.4f}, test={test_accuracy:.4f}")

    best_result = max(tuning_results, key=lambda result: float(result["test_acc"]))
    if config.make_plots:
        output_dir = config.output_dir
        plot_accuracy_comparison(
            list(config.tuning_depths),
            test_accuracies,
            output_dir / "accuracy_vs_depth.png",
        )
        plot_learning_curve(
            list(config.tuning_depths),
            train_accuracies,
            test_accuracies,
            output_dir / "learning_curve.png",
        )
        metrics = {
            "train_acc": accuracy_score_numpy(y_train_sample, model.predict(X_train_sample)),
            "test_acc": accuracy,
            "precision_0": float(report["Class 0"]["precision"]),
            "precision_1": float(report["Class 1"]["precision"]),
            "recall_0": float(report["Class 0"]["recall"]),
            "recall_1": float(report["Class 1"]["recall"]),
            "f1_0": float(report["Class 0"]["f1-score"]),
            "f1_1": float(report["Class 1"]["f1-score"]),
        }
        plot_all_metrics(metrics, output_dir / "all_metrics.png")

        small_X, small_y = _sample_training_data(
            X_train_sample,
            y_train_sample,
            min(2_000, len(X_train_sample)),
            config.random_state + 3,
        )
        small_model = DecisionTreeNumPy(
            max_depth=3,
            min_samples_split=50,
            criterion=config.criterion,
            random_state=config.random_state,
        ).fit(small_X, small_y)
        small_model.print_tree(feature_names=FEATURE_NAMES)
        plot_tree_viz(small_model.tree, feature_names=FEATURE_NAMES, output_path=output_dir / "decision_tree_viz.png")

    print("\nBest tuned model:")
    print(
        f"max_depth={best_result['max_depth']}, actual_depth={best_result['actual_depth']}, "
        f"leaves={best_result['n_leaves']}, test_accuracy={float(best_result['test_acc']):.4f}"
    )
    if config.make_plots:
        print(f"Visualizations saved to {Path(config.output_dir).resolve()}")

    return ExperimentResult(model, report, matrix, tuning_results, best_result)

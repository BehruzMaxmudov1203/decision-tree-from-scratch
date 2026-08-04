"""Evaluation helpers implemented with NumPy."""

from __future__ import annotations

import numpy as np


def train_test_split_numpy(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle and split arrays into train and test partitions."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(X) != len(y) or len(X) < 2:
        raise ValueError("X and y must have the same length and at least two rows")

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))
    test_count = max(1, int(len(X) * test_size))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def accuracy_score_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the fraction of correctly classified samples."""

    true = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if true.shape != predicted.shape or true.size == 0:
        raise ValueError("y_true and y_pred must have the same non-zero shape")
    return float(np.mean(true == predicted))


def classification_report_numpy(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, object]:
    """Return precision, recall, F1, support, and accuracy by class."""

    true = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if true.shape != predicted.shape or true.size == 0:
        raise ValueError("y_true and y_pred must have the same non-zero shape")

    classes = np.unique(np.concatenate([true, predicted]))
    report: dict[str, object] = {}
    for cls in classes:
        true_positive = int(np.sum((true == cls) & (predicted == cls)))
        false_positive = int(np.sum((true != cls) & (predicted == cls)))
        false_negative = int(np.sum((true == cls) & (predicted != cls)))
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        report[f"Class {cls}"] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": int(np.sum(true == cls)),
        }

    report["accuracy"] = accuracy_score_numpy(true, predicted)
    return report


def confusion_matrix_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return a confusion matrix for the binary Adult target labels."""

    true = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if true.shape != predicted.shape or true.size == 0:
        raise ValueError("y_true and y_pred must have the same non-zero shape")
    if not np.isin(np.concatenate([true, predicted]), [0, 1]).all():
        raise ValueError("confusion_matrix_numpy expects labels 0 and 1")

    matrix = np.zeros((2, 2), dtype=int)
    np.add.at(matrix, (true.astype(int), predicted.astype(int)), 1)
    return matrix

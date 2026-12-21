"""Cross-validated hyperparameter selection implemented with NumPy.

Model selection must only ever see training rows. The functions in this module
therefore take a single ``(X, y)`` pair and split it into folds internally; the
held-out test set is evaluated separately, once, after a model has been chosen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .metrics import accuracy_score_numpy
from .model import DecisionTreeNumPy


def stratified_k_fold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int | None = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_indices, validation_indices)`` pairs for stratified K-fold.

    Rows of each class are shuffled with a seeded generator and dealt to the
    folds in turn, so every fold keeps approximately the overall class ratio.
    """

    target = np.asarray(y)
    if target.ndim != 1:
        raise ValueError("y must be a one-dimensional target vector")
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")

    _, encoded = np.unique(target, return_inverse=True)
    encoded = encoded.reshape(-1)
    class_counts = np.bincount(encoded)
    if class_counts.min() < n_splits:
        raise ValueError(
            f"Every class needs at least n_splits={n_splits} rows; "
            f"the smallest class has {int(class_counts.min())}"
        )

    rng = np.random.default_rng(random_state)
    fold_of_row = np.empty(len(target), dtype=int)
    for class_index in range(len(class_counts)):
        rows = rng.permutation(np.flatnonzero(encoded == class_index))
        fold_of_row[rows] = np.arange(len(rows)) % n_splits

    return [
        (np.flatnonzero(fold_of_row != fold), np.flatnonzero(fold_of_row == fold))
        for fold in range(n_splits)
    ]


def grid_search_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Mapping[str, Sequence[Any]],
    base_params: Mapping[str, Any] | None = None,
    n_splits: int = 5,
    random_state: int | None = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select ``DecisionTreeNumPy`` parameters by stratified K-fold accuracy.

    Only ``X_train`` and ``y_train`` are used. Candidates are evaluated in the
    order of the grid; when two candidates have the same mean validation
    accuracy, the earlier one (for an ascending depth grid, the shallower
    tree) is kept.

    Returns the selected parameters and one result dictionary per candidate.
    """

    features = np.asarray(X_train, dtype=float)
    target = np.asarray(y_train)
    if len(features) != len(target):
        raise ValueError("X_train and y_train must have the same number of rows")
    if not param_grid:
        raise ValueError("param_grid must contain at least one parameter")

    names = list(param_grid)
    value_lists = [list(param_grid[name]) for name in names]
    if any(len(values) == 0 for values in value_lists):
        raise ValueError("Every parameter in param_grid needs at least one value")

    folds = stratified_k_fold_indices(target, n_splits=n_splits, random_state=random_state)
    fixed = dict(base_params or {})

    results: list[dict[str, Any]] = []
    for combination in _product(value_lists):
        candidate = dict(zip(names, combination))
        validation_scores: list[float] = []
        train_scores: list[float] = []
        for train_rows, validation_rows in folds:
            model = DecisionTreeNumPy(**fixed, **candidate).fit(features[train_rows], target[train_rows])
            train_scores.append(
                accuracy_score_numpy(target[train_rows], model.predict(features[train_rows]))
            )
            validation_scores.append(
                accuracy_score_numpy(target[validation_rows], model.predict(features[validation_rows]))
            )
        results.append(
            {
                "params": candidate,
                "fold_accuracies": validation_scores,
                "mean_accuracy": float(np.mean(validation_scores)),
                "std_accuracy": float(np.std(validation_scores)),
                "mean_train_accuracy": float(np.mean(train_scores)),
            }
        )

    best = results[0]
    for result in results[1:]:
        if result["mean_accuracy"] > best["mean_accuracy"]:
            best = result
    return dict(best["params"]), results


def _product(value_lists: list[list[Any]]) -> list[tuple[Any, ...]]:
    combinations: list[tuple[Any, ...]] = [()]
    for values in value_lists:
        combinations = [prefix + (value,) for prefix in combinations for value in values]
    return combinations

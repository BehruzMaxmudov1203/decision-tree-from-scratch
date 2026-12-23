import numpy as np
import pytest

from decision_tree.model_selection import grid_search_cv, stratified_k_fold_indices


def test_stratified_folds_partition_rows_and_keep_class_ratio() -> None:
    y = np.array([0] * 80 + [1] * 20)
    folds = stratified_k_fold_indices(y, n_splits=5, random_state=0)

    validation = np.concatenate([val for _, val in folds])
    assert np.array_equal(np.sort(validation), np.arange(len(y)))
    for train_rows, validation_rows in folds:
        assert np.intersect1d(train_rows, validation_rows).size == 0
        assert len(train_rows) + len(validation_rows) == len(y)
        assert np.sum(y[validation_rows] == 1) == 4


def test_stratified_folds_are_reproducible() -> None:
    y = np.array([0, 1] * 25)
    first = stratified_k_fold_indices(y, n_splits=5, random_state=3)
    second = stratified_k_fold_indices(y, n_splits=5, random_state=3)

    for (train_a, val_a), (train_b, val_b) in zip(first, second):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(val_a, val_b)


def test_stratified_folds_reject_invalid_input() -> None:
    with pytest.raises(ValueError, match="n_splits"):
        stratified_k_fold_indices(np.array([0, 1, 0, 1]), n_splits=1)
    with pytest.raises(ValueError, match="at least n_splits"):
        stratified_k_fold_indices(np.array([0, 0, 0, 0, 0, 1]), n_splits=5)


def test_grid_search_selects_the_best_mean_cv_accuracy() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)  # needs depth 2

    selected, results = grid_search_cv(
        X, y, {"max_depth": [1, 2, 3]}, base_params={"criterion": "gini"}, n_splits=5, random_state=0
    )

    means = [result["mean_accuracy"] for result in results]
    assert [result["params"]["max_depth"] for result in results] == [1, 2, 3]
    assert selected["max_depth"] == results[int(np.argmax(means))]["params"]["max_depth"]
    assert selected["max_depth"] >= 2
    assert all(len(result["fold_accuracies"]) == 5 for result in results)


def test_grid_search_breaks_ties_in_favour_of_the_first_candidate() -> None:
    X = np.arange(40, dtype=float).reshape(-1, 1)
    y = (X[:, 0] >= 20).astype(int)  # one split is enough, deeper trees score the same

    selected, results = grid_search_cv(X, y, {"max_depth": [1, 4, 8]}, n_splits=5, random_state=0)

    assert len({result["mean_accuracy"] for result in results}) == 1
    assert selected == {"max_depth": 1}

"""Compare DecisionTreeNumPy with scikit-learn's DecisionTreeClassifier.

Both implementations grow greedy binary trees that maximise the impurity
decrease, with midpoint thresholds and the same stopping parameters. Features
are cast to float32 first because scikit-learn stores X as float32 internally.

Expected differences come only from ties: when several splits have exactly the
same impurity decrease, DecisionTreeNumPy keeps the lowest feature index while
scikit-learn visits features in a random order (``random_state``). The tests
therefore check (1) exact equality where ties are absent, (2) the root split
and its gain, which are unaffected by later ties, and (3) a documented
agreement tolerance on a standard dataset where ties do occur.
"""

import numpy as np
import pytest

sklearn_datasets = pytest.importorskip("sklearn.datasets")
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from decision_tree.model import DecisionTreeNumPy  # noqa: E402

SKLEARN_SEEDS = range(5)

# Tolerance for the breast-cancer comparison (171 held-out rows): every
# scikit-learn seed must agree on at least 95% of the rows, and the closest
# seed on at least 99%.
MIN_AGREEMENT_PER_SEED = 0.95
MIN_BEST_AGREEMENT = 0.99


def _as_float32(X: np.ndarray) -> np.ndarray:
    return X.astype(np.float32).astype(np.float64)


def _sklearn_root_gain(model: DecisionTreeClassifier) -> float:
    tree = model.tree_
    left, right = tree.children_left[0], tree.children_right[0]
    n = tree.weighted_n_node_samples
    children = (n[left] * tree.impurity[left] + n[right] * tree.impurity[right]) / n[0]
    return float(tree.impurity[0] - children)


@pytest.mark.parametrize("criterion", ["entropy", "gini"])
def test_root_split_matches_sklearn(criterion: str) -> None:
    X, y = sklearn_datasets.load_breast_cancer(return_X_y=True)
    X = _as_float32(X)

    ours = DecisionTreeNumPy(criterion=criterion, max_depth=4).fit(X, y)
    reference = DecisionTreeClassifier(criterion=criterion, max_depth=4, random_state=0).fit(X, y)

    assert ours.tree is not None
    assert ours.tree["feature"] == reference.tree_.feature[0]
    assert ours.tree["threshold"] == pytest.approx(reference.tree_.threshold[0], rel=1e-7)
    assert ours.tree["gain"] == pytest.approx(_sklearn_root_gain(reference), abs=1e-12)


@pytest.mark.parametrize("criterion", ["entropy", "gini"])
@pytest.mark.parametrize("data_seed", [0, 1, 2])
def test_predictions_match_sklearn_exactly_without_ties(criterion: str, data_seed: int) -> None:
    X, y = sklearn_datasets.make_classification(
        n_samples=1500, n_features=8, n_informative=5, n_redundant=0, random_state=data_seed
    )
    X = _as_float32(X)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    params = dict(criterion=criterion, max_depth=6, min_samples_split=40, min_samples_leaf=20)

    ours = DecisionTreeNumPy(**params).fit(X_train, y_train)
    for seed in SKLEARN_SEEDS:
        reference = DecisionTreeClassifier(random_state=seed, **params).fit(X_train, y_train)
        assert np.array_equal(ours.predict(X_test), reference.predict(X_test))
        assert np.array_equal(ours.predict(X_train), reference.predict(X_train))
        assert ours.get_depth() == reference.get_depth()
        assert ours.get_n_leaves() == reference.get_n_leaves()


@pytest.mark.parametrize("criterion", ["entropy", "gini"])
@pytest.mark.parametrize("max_depth", [3, None])
def test_predictions_agree_with_sklearn_on_breast_cancer(criterion: str, max_depth: int | None) -> None:
    X, y = sklearn_datasets.load_breast_cancer(return_X_y=True)
    X = _as_float32(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

    ours = DecisionTreeNumPy(criterion=criterion, max_depth=max_depth).fit(X_train, y_train)
    our_predictions = ours.predict(X_test)
    our_accuracy = np.mean(our_predictions == y_test)

    agreements = []
    for seed in SKLEARN_SEEDS:
        reference = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, random_state=seed)
        reference.fit(X_train, y_train)
        reference_predictions = reference.predict(X_test)
        agreements.append(np.mean(our_predictions == reference_predictions))
        assert abs(our_accuracy - np.mean(reference_predictions == y_test)) <= 1 - MIN_AGREEMENT_PER_SEED
        assert ours.get_depth() == reference.get_depth()

    assert min(agreements) >= MIN_AGREEMENT_PER_SEED
    assert max(agreements) >= MIN_BEST_AGREEMENT

import numpy as np
import pytest

from decision_tree.model import DecisionTreeNumPy


def test_tree_learns_a_simple_threshold() -> None:
    X = np.arange(8, dtype=float).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    model = DecisionTreeNumPy(max_depth=2, min_samples_leaf=1).fit(X, y)

    assert np.array_equal(model.predict(X), y)
    assert model.get_depth() == 1
    assert model.get_n_leaves() == 2
    assert model.feature_importances_ is not None
    assert model.feature_importances_[0] == 1.0


def test_tree_supports_gini_and_single_leaf() -> None:
    model = DecisionTreeNumPy(max_depth=0, criterion="gini").fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([0, 1, 1])
    )

    assert np.array_equal(model.predict(np.array([[10.0], [-1.0]])), np.array([1, 1]))
    assert model.get_depth() == 0
    assert model.get_n_leaves() == 1


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeNumPy(criterion="invalid")
    with pytest.raises(ValueError, match="min_samples_split"):
        DecisionTreeNumPy(min_samples_split=1)


def _brute_force_best_gain(model: DecisionTreeNumPy, X: np.ndarray, y: np.ndarray) -> float:
    """Evaluate every midpoint of every feature with the reference gain function."""

    best = 0.0
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])
        for threshold in (values[:-1] + values[1:]) / 2.0:
            mask = X[:, feature] <= threshold
            best = max(best, model._information_gain(y, y[mask], y[~mask]))
    return best


@pytest.mark.parametrize("criterion", ["entropy", "gini"])
@pytest.mark.parametrize("min_samples_leaf", [1, 4])
def test_exact_split_search_finds_the_best_midpoint(criterion: str, min_samples_leaf: int) -> None:
    rng = np.random.default_rng(0)
    # Integer-valued features create many repeated values and tied candidates.
    X = rng.integers(0, 15, size=(120, 4)).astype(float)
    y = (X[:, 0] + rng.normal(0, 3, size=120) > 7).astype(int)
    model = DecisionTreeNumPy(criterion=criterion, min_samples_leaf=min_samples_leaf).fit(X, y)

    feature, threshold, gain = model._find_best_split(X, y)

    assert feature is not None and threshold is not None
    assert gain == pytest.approx(_brute_force_best_gain(model, X, y), abs=1e-12)
    left = X[:, feature] <= threshold
    assert left.sum() >= min_samples_leaf and (~left).sum() >= min_samples_leaf


def test_fitted_tree_does_not_depend_on_random_state() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    y = (X[:, 0] * X[:, 1] + 0.3 * rng.normal(size=400) > 0).astype(int)

    trees = [DecisionTreeNumPy(max_depth=6, random_state=seed).fit(X, y) for seed in (0, 1, 42, None)]

    for other in trees[1:]:
        assert other.tree == trees[0].tree
        assert np.array_equal(other.predict(X), trees[0].predict(X))


def test_limited_threshold_search_is_deterministic() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] > 0.2).astype(int)

    first = DecisionTreeNumPy(max_depth=4, max_thresholds=10, random_state=0).fit(X, y)
    second = DecisionTreeNumPy(max_depth=4, max_thresholds=10, random_state=99).fit(X, y)

    assert first.tree == second.tree


def test_threshold_stays_between_adjacent_floats() -> None:
    low = 1.0
    high = np.nextafter(low, 2.0)
    X = np.array([[low], [low], [high], [high]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeNumPy(max_depth=1).fit(X, y)

    assert np.array_equal(model.predict(X), y)

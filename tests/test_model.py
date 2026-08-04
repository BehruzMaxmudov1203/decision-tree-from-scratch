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

"""Input validation and reproducibility contracts for DecisionTreeNumPy."""

import numpy as np
import pytest

from decision_tree.model import DecisionTreeNumPy


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    return X, (X[:, 0] > 0).astype(int)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_depth": -1}, "max_depth"),
        ({"min_samples_split": 1}, "min_samples_split"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
        ({"criterion": "log_loss"}, "criterion"),
        ({"max_thresholds": 0}, "max_thresholds"),
    ],
)
def test_invalid_parameters_are_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DecisionTreeNumPy(**kwargs)


@pytest.mark.parametrize("method", ["predict", "get_depth", "get_n_leaves"])
def test_methods_require_a_fitted_model(method: str) -> None:
    model = DecisionTreeNumPy()
    with pytest.raises(RuntimeError, match="fitted"):
        if method == "predict":
            model.predict(np.zeros((1, 2)))
        else:
            getattr(model, method)()


def test_predict_rejects_a_different_number_of_features(data) -> None:
    X, y = data
    model = DecisionTreeNumPy(max_depth=2).fit(X, y)

    with pytest.raises(ValueError, match="feature shape"):
        model.predict(np.zeros((2, 4)))


def test_single_row_prediction_is_supported(data) -> None:
    X, y = data
    model = DecisionTreeNumPy(max_depth=2).fit(X, y)

    assert model.predict(X[0]).shape == (1,)


@pytest.mark.parametrize(
    ("X", "y", "message"),
    [
        (np.zeros(5), np.zeros(5), "two-dimensional"),
        (np.zeros((5, 2)), np.zeros((5, 1)), "one-dimensional"),
        (np.zeros((5, 2)), np.zeros(4), "same non-zero number"),
        (np.zeros((0, 2)), np.zeros(0), "same non-zero number"),
        (np.array([[0.0, np.nan], [1.0, 2.0]]), np.array([0, 1]), "NaN"),
        (np.array([[0.0, np.inf], [1.0, 2.0]]), np.array([0, 1]), "infinite"),
    ],
)
def test_fit_rejects_invalid_training_data(X: np.ndarray, y: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DecisionTreeNumPy().fit(X, y)


def test_string_labels_are_returned_unchanged(data) -> None:
    X, y = data
    labels = np.where(y == 1, "high", "low")

    model = DecisionTreeNumPy(max_depth=3).fit(X, labels)

    assert set(model.predict(X)) <= {"high", "low"}
    assert list(model.classes_) == ["high", "low"]


def test_refitting_is_reproducible(data) -> None:
    X, y = data
    model = DecisionTreeNumPy(max_depth=4)

    first = model.fit(X, y).tree
    second = model.fit(X, y).tree

    assert first == second
    assert np.array_equal(
        DecisionTreeNumPy(max_depth=4).fit(X, y).predict(X), model.predict(X)
    )

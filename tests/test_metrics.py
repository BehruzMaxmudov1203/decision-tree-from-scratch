import numpy as np

from decision_tree.metrics import (
    accuracy_score_numpy,
    classification_report_numpy,
    confusion_matrix_numpy,
    train_test_split_numpy,
)


def test_metrics_match_expected_binary_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    assert accuracy_score_numpy(y_true, y_pred) == 0.75
    report = classification_report_numpy(y_true, y_pred)
    assert report["Class 0"]["precision"] == 1.0
    assert report["Class 0"]["recall"] == 0.5
    assert report["Class 1"]["recall"] == 1.0
    assert np.array_equal(confusion_matrix_numpy(y_true, y_pred), np.array([[1, 1], [0, 2]]))


def test_train_test_split_is_reproducible() -> None:
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    split_one = train_test_split_numpy(X, y, test_size=0.3, random_state=7)
    split_two = train_test_split_numpy(X, y, test_size=0.3, random_state=7)

    for first, second in zip(split_one, split_two):
        assert np.array_equal(first, second)
    assert split_one[0].shape[0] == 7
    assert split_one[1].shape[0] == 3

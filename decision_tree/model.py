"""A small decision tree classifier implemented with NumPy only."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

TreeNode = dict[str, Any]


class DecisionTreeNumPy:
    """A greedy binary decision tree classifier.

    Continuous and integer-encoded categorical features are split with
    ``feature <= threshold``. The implementation supports entropy and Gini
    impurity and intentionally has no dependency on scikit-learn.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "entropy",
        random_state: int | None = 42,
        max_thresholds: int = 100,
    ) -> None:
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if criterion not in {"entropy", "gini"}:
            raise ValueError("criterion must be 'entropy' or 'gini'")
        if max_thresholds < 1:
            raise ValueError("max_thresholds must be at least 1")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.random_state = random_state
        self.max_thresholds = max_thresholds
        self.tree: TreeNode | None = None
        self.n_features: int | None = None
        self.n_classes: int | None = None
        self.feature_importances_: np.ndarray | None = None
        self.training_time = 0.0
        self._rng = np.random.default_rng(random_state)

    @staticmethod
    def _entropy(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return float(-np.sum(probabilities * np.log2(probabilities)))

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return float(1.0 - np.sum(probabilities**2))

    def _impurity(self, y: np.ndarray) -> float:
        if self.criterion == "entropy":
            return self._entropy(y)
        return self._gini(y)

    def _information_gain(
        self, y: np.ndarray, y_left: np.ndarray, y_right: np.ndarray
    ) -> float:
        if len(y_left) < self.min_samples_leaf or len(y_right) < self.min_samples_leaf:
            return 0.0

        parent_impurity = self._impurity(y)
        weighted_children = (
            len(y_left) / len(y) * self._impurity(y_left)
            + len(y_right) / len(y) * self._impurity(y_right)
        )
        return max(0.0, parent_impurity - weighted_children)

    def _find_best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        best_feature: int | None = None
        best_threshold: float | None = None
        best_gain = 0.0

        for feature_index in range(X.shape[1]):
            sorted_values = np.sort(np.unique(X[:, feature_index]))
            if len(sorted_values) < 2:
                continue

            thresholds = (sorted_values[:-1] + sorted_values[1:]) / 2.0
            if len(thresholds) > self.max_thresholds:
                selected = self._rng.choice(
                    len(thresholds), self.max_thresholds, replace=False
                )
                thresholds = np.sort(thresholds[selected])

            values = X[:, feature_index]
            for threshold in thresholds:
                left_mask = values <= threshold
                y_left = y[left_mask]
                y_right = y[~left_mask]
                gain = self._information_gain(y, y_left, y_right)
                if gain > best_gain:
                    best_feature = feature_index
                    best_threshold = float(threshold)
                    best_gain = gain

        return best_feature, best_threshold, best_gain

    @staticmethod
    def _leaf(y: np.ndarray) -> TreeNode:
        labels, counts = np.unique(y, return_counts=True)
        majority_class = labels[np.argmax(counts)]
        return {
            "type": "leaf",
            "class": majority_class,
            "n_samples": int(len(y)),
            "class_counts": dict(zip(labels.tolist(), counts.tolist())),
        }

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> TreeNode:
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
            or len(np.unique(y)) == 1
        ):
            return self._leaf(y)

        feature, threshold, gain = self._find_best_split(X, y)
        if feature is None or threshold is None or gain <= 0.0:
            return self._leaf(y)

        left_mask = X[:, feature] <= threshold
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[~left_mask], y[~left_mask]

        assert self.feature_importances_ is not None
        self.feature_importances_[feature] += gain * len(y)

        return {
            "type": "node",
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(X_left, y_left, depth + 1),
            "right": self._build_tree(X_right, y_right, depth + 1),
            "gain": gain,
            "n_samples": int(len(y)),
            "depth": depth,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeNumPy:
        """Fit the tree and return ``self``."""

        features = np.asarray(X, dtype=float)
        target = np.asarray(y)
        if features.ndim != 2:
            raise ValueError("X must be a two-dimensional feature matrix")
        if target.ndim != 1:
            raise ValueError("y must be a one-dimensional target vector")
        if len(features) != len(target) or len(target) == 0:
            raise ValueError("X and y must contain the same non-zero number of rows")
        if not np.isfinite(features).all():
            raise ValueError("X contains NaN or infinite values")

        start_time = time.perf_counter()
        self._rng = np.random.default_rng(self.random_state)
        self.n_features = features.shape[1]
        self.n_classes = len(np.unique(target))
        self.feature_importances_ = np.zeros(self.n_features, dtype=float)
        self.tree = self._build_tree(features, target)

        total_importance = self.feature_importances_.sum()
        if total_importance > 0:
            self.feature_importances_ /= total_importance
        self.training_time = time.perf_counter() - start_time
        return self

    def _require_fitted(self) -> TreeNode:
        if self.tree is None:
            raise RuntimeError("DecisionTreeNumPy must be fitted before prediction")
        return self.tree

    def _predict_sample(self, x: np.ndarray, node: TreeNode) -> Any:
        if node["type"] == "leaf":
            return node["class"]
        if x[node["feature"]] <= node["threshold"]:
            return self._predict_sample(x, node["left"])
        return self._predict_sample(x, node["right"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict a class for each row in ``X``."""

        root = self._require_fitted()
        features = np.asarray(X, dtype=float)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("X has an incompatible feature shape")
        return np.array([self._predict_sample(row, root) for row in features])

    def get_depth(self) -> int:
        """Return the longest path from the root to a leaf."""

        return self._get_depth_recursive(self._require_fitted())

    def _get_depth_recursive(self, node: TreeNode) -> int:
        if node["type"] == "leaf":
            return 0
        return 1 + max(
            self._get_depth_recursive(node["left"]),
            self._get_depth_recursive(node["right"]),
        )

    def get_n_leaves(self) -> int:
        """Return the number of leaves in the fitted tree."""

        return self._get_n_leaves_recursive(self._require_fitted())

    def _get_n_leaves_recursive(self, node: TreeNode) -> int:
        if node["type"] == "leaf":
            return 1
        return self._get_n_leaves_recursive(node["left"]) + self._get_n_leaves_recursive(
            node["right"]
        )

    def print_tree(
        self,
        node: TreeNode | None = None,
        depth: int = 0,
        feature_names: list[str] | None = None,
    ) -> None:
        """Print a readable representation of the fitted tree."""

        if node is None:
            node = self._require_fitted()
            print("=" * 70)
            print("DECISION TREE (NumPy from Scratch)")
            print("=" * 70)

        indent = "  " * depth
        if node["type"] == "leaf":
            print(f"{indent}-> Leaf: class={node['class']}, n_samples={node['n_samples']}")
            return

        feature_name = (
            f"X[{node['feature']}]"
            if feature_names is None
            else feature_names[node["feature"]]
        )
        print(
            f"{indent}-> Node: {feature_name} <= {node['threshold']:.2f}, "
            f"n_samples={node['n_samples']}, gain={node['gain']:.4f}"
        )
        print(f"{indent}  Left:")
        self.print_tree(node["left"], depth + 1, feature_names)
        print(f"{indent}  Right:")
        self.print_tree(node["right"], depth + 1, feature_names)

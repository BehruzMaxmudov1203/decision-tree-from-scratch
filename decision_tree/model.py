"""A small decision tree classifier implemented with NumPy only."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

TreeNode = dict[str, Any]

# Gains closer than this are treated as ties (the earlier candidate wins).
_GAIN_TOLERANCE = 1e-12


class DecisionTreeNumPy:
    """A greedy binary decision tree classifier.

    Continuous and integer-encoded categorical features are split with
    ``feature <= threshold``. The implementation supports entropy and Gini
    impurity and intentionally has no dependency on scikit-learn.

    Split search is exact and deterministic: for every feature the rows are
    sorted once, class counts are accumulated with a cumulative sum, and every
    midpoint between two consecutive distinct values is evaluated. Ties are
    broken in favour of the lower feature index and then the lower threshold.

    Parameters
    ----------
    max_depth:
        Maximum depth of the tree, or ``None`` for no limit.
    min_samples_split:
        Minimum number of rows a node needs before a split is attempted.
    min_samples_leaf:
        Minimum number of rows in each child of a split.
    criterion:
        ``"entropy"`` or ``"gini"``.
    random_state:
        Kept for backward compatibility. The split search no longer uses
        random numbers, so this value does not change the fitted tree.
    max_thresholds:
        ``None`` (default) evaluates every candidate threshold. An integer
        limits the search to that many candidates per feature and node,
        chosen evenly spaced over the sorted distinct values (deterministic).
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "entropy",
        random_state: int | None = 42,
        max_thresholds: int | None = None,
    ) -> None:
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if criterion not in {"entropy", "gini"}:
            raise ValueError("criterion must be 'entropy' or 'gini'")
        if max_thresholds is not None and max_thresholds < 1:
            raise ValueError("max_thresholds must be at least 1 or None")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.random_state = random_state
        self.max_thresholds = max_thresholds
        self.tree: TreeNode | None = None
        self.n_features: int | None = None
        self.n_classes: int | None = None
        self.classes_: np.ndarray | None = None
        self.feature_importances_: np.ndarray | None = None
        self.training_time = 0.0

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

    def _impurity_from_counts(self, counts: np.ndarray, totals: np.ndarray) -> np.ndarray:
        """Return the impurity of every row of a ``(m, n_classes)`` count matrix."""

        probabilities = counts / totals[:, np.newaxis]
        if self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                log_probabilities = np.where(probabilities > 0, np.log2(probabilities), 0.0)
            return -np.sum(probabilities * log_probabilities, axis=1)
        return 1.0 - np.sum(probabilities**2, axis=1)

    def _candidate_positions(self, sorted_values: np.ndarray, n_samples: int) -> np.ndarray:
        """Return split positions ``i`` (left = first ``i + 1`` sorted rows)."""

        positions = np.flatnonzero(sorted_values[:-1] < sorted_values[1:])
        if self.max_thresholds is not None and len(positions) > self.max_thresholds:
            picks = np.linspace(0, len(positions) - 1, self.max_thresholds).round().astype(int)
            positions = positions[np.unique(picks)]
        left_sizes = positions + 1
        valid = (left_sizes >= self.min_samples_leaf) & (
            n_samples - left_sizes >= self.min_samples_leaf
        )
        return positions[valid]

    def _find_best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        """Find the best split for encoded labels ``y`` (values ``0..n_classes-1``)."""

        assert self.n_classes is not None
        n_samples = len(y)
        parent_counts = np.bincount(y, minlength=self.n_classes).astype(float)
        parent_impurity = float(
            self._impurity_from_counts(parent_counts[np.newaxis, :], np.array([float(n_samples)]))[0]
        )
        one_hot = np.eye(self.n_classes)[y]

        best_feature: int | None = None
        best_threshold: float | None = None
        best_gain = 0.0

        for feature_index in range(X.shape[1]):
            order = np.argsort(X[:, feature_index], kind="stable")
            sorted_values = X[order, feature_index]
            positions = self._candidate_positions(sorted_values, n_samples)
            if len(positions) == 0:
                continue

            left_counts = np.cumsum(one_hot[order], axis=0)[positions]
            right_counts = parent_counts - left_counts
            left_sizes = (positions + 1).astype(float)
            right_sizes = n_samples - left_sizes
            weighted_children = (
                left_sizes * self._impurity_from_counts(left_counts, left_sizes)
                + right_sizes * self._impurity_from_counts(right_counts, right_sizes)
            ) / n_samples
            gains = parent_impurity - weighted_children

            local_best = int(np.argmax(gains))
            gain = float(gains[local_best])
            if gain > best_gain + _GAIN_TOLERANCE:
                position = positions[local_best]
                lower = sorted_values[position]
                upper = sorted_values[position + 1]
                threshold = (lower + upper) / 2.0
                if not lower <= threshold < upper:
                    # Adjacent floats can round the midpoint up to ``upper``.
                    threshold = lower
                best_feature = feature_index
                best_threshold = float(threshold)
                best_gain = gain

        return best_feature, best_threshold, best_gain

    def _leaf(self, counts: np.ndarray) -> TreeNode:
        assert self.classes_ is not None
        present = np.flatnonzero(counts)
        return {
            "type": "leaf",
            "class": self.classes_[int(np.argmax(counts))],
            "n_samples": int(counts.sum()),
            "class_counts": dict(
                zip(self.classes_[present].tolist(), counts[present].astype(int).tolist())
            ),
        }

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> TreeNode:
        assert self.n_classes is not None
        counts = np.bincount(y, minlength=self.n_classes)
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
            or np.count_nonzero(counts) == 1
        ):
            return self._leaf(counts)

        feature, threshold, gain = self._find_best_split(X, y)
        if feature is None or threshold is None or gain <= 0.0:
            return self._leaf(counts)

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
        self.classes_, encoded_target = np.unique(target, return_inverse=True)
        self.n_features = features.shape[1]
        self.n_classes = len(self.classes_)
        self.feature_importances_ = np.zeros(self.n_features, dtype=float)
        self.tree = self._build_tree(features, encoded_target.reshape(-1))

        total_importance = self.feature_importances_.sum()
        if total_importance > 0:
            self.feature_importances_ /= total_importance
        self.training_time = time.perf_counter() - start_time
        return self

    def _require_fitted(self) -> TreeNode:
        if self.tree is None:
            raise RuntimeError("DecisionTreeNumPy must be fitted before prediction")
        return self.tree

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict a class for each row in ``X``."""

        root = self._require_fitted()
        assert self.classes_ is not None
        features = np.asarray(X, dtype=float)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("X has an incompatible feature shape")

        predictions = np.empty(len(features), dtype=self.classes_.dtype)
        stack: list[tuple[TreeNode, np.ndarray]] = [(root, np.arange(len(features)))]
        while stack:
            node, rows = stack.pop()
            if len(rows) == 0:
                continue
            if node["type"] == "leaf":
                predictions[rows] = node["class"]
                continue
            goes_left = features[rows, node["feature"]] <= node["threshold"]
            stack.append((node["left"], rows[goes_left]))
            stack.append((node["right"], rows[~goes_left]))
        return predictions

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

"""Data loading and preprocessing for the Adult income dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DEFAULT_DATA_PATH

FEATURE_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "gender",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]

CATEGORICAL_INDICES = (1, 3, 5, 6, 7, 8, 9, 13)
TARGET_INDEX = 14
EXPECTED_COLUMN_COUNT = 15


def _read_csv(path: Path) -> np.ndarray:
    """Read a CSV as strings while keeping a two-dimensional shape."""

    try:
        data = np.genfromtxt(path, delimiter=",", dtype=str, encoding="utf-8", ndmin=2)
    except OSError as exc:
        raise FileNotFoundError(f"Could not read dataset: {path}") from exc

    if data.size == 0:
        raise ValueError(f"Dataset is empty: {path}")

    return np.char.strip(data.astype(str))


def _encode_column(values: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Encode categorical string values and return the mapping used."""

    unique_values = np.unique(values)
    mapping = {value: index for index, value in enumerate(unique_values)}
    encoded = np.array([mapping[value] for value in values], dtype=float)
    return encoded, mapping


def _numeric_column(values: np.ndarray) -> np.ndarray:
    """Convert a numeric column, retaining invalid values as NaN."""

    try:
        return values.astype(float)
    except ValueError:
        converted = np.full(values.shape, np.nan, dtype=float)
        for index, value in enumerate(values):
            try:
                converted[index] = float(value)
            except ValueError:
                pass
        return converted


def _encode_target(values: np.ndarray) -> np.ndarray:
    """Map the two Adult income labels to zero and one."""

    normalized = np.char.strip(values)
    target = np.empty(len(normalized), dtype=int)
    for index, value in enumerate(normalized):
        if value in {">50K", ">50K."}:
            target[index] = 1
        elif value in {"<=50K", "<=50K."}:
            target[index] = 0
        else:
            raise ValueError(f"Unexpected target value at row {index}: {value!r}")
    return target


def load_adult_data(
    file_path: str | Path = DEFAULT_DATA_PATH,
    *,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[str, int]]]:
    """Load, encode, and clean the Adult income dataset.

    The return value keeps the original project's public shape: feature matrix
    ``X``, integer target vector ``y``, and categorical mappings keyed by the
    original feature index.
    """

    path = Path(file_path)
    if verbose:
        print(f"\n📥 Loading Adult dataset from {path}...")

    data = _read_csv(path)
    if data.shape[1] != EXPECTED_COLUMN_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COLUMN_COUNT} columns, found {data.shape[1]} in {path}"
        )

    if data[0, 0].lower() == "age":
        data = data[1:]
    if len(data) == 0:
        raise ValueError(f"Dataset contains a header but no rows: {path}")

    features = np.empty((len(data), len(FEATURE_NAMES)), dtype=float)
    category_maps: dict[int, dict[str, int]] = {}

    for index in range(len(FEATURE_NAMES)):
        if index in CATEGORICAL_INDICES:
            features[:, index], category_maps[index] = _encode_column(data[:, index])
        else:
            features[:, index] = _numeric_column(data[:, index])

    target = _encode_target(data[:, TARGET_INDEX])
    valid_rows = ~np.isnan(features).any(axis=1)
    features = features[valid_rows]
    target = target[valid_rows]

    if len(features) == 0:
        raise ValueError("No valid rows remain after cleaning the dataset")

    if verbose:
        class_zero = int(np.sum(target == 0))
        class_one = int(np.sum(target == 1))
        print("  ✅ Dataset cleaned")
        print(f"     Samples: {len(features)}")
        print(f"     Features: {features.shape[1]}")
        print(f"     <=50K: {class_zero} ({class_zero / len(target) * 100:.1f}%)")
        print(f"     >50K:  {class_one} ({class_one / len(target) * 100:.1f}%)")

    return features, target, category_maps

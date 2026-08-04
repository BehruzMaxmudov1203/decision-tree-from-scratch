"""Configuration defaults for the command-line experiment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "adult11.csv"


def _default_data_path() -> Path:
    return Path(os.getenv("DATA_PATH", DEFAULT_DATA_PATH))


def _default_output_dir() -> Path:
    return Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "outputs"))


@dataclass(frozen=True)
class ExperimentConfig:
    """Runtime settings for a reproducible experiment."""

    data_path: Path = field(default_factory=_default_data_path)
    output_dir: Path = field(default_factory=_default_output_dir)
    test_size: float = 0.30
    random_state: int = 42
    sample_size: int = 5_000
    max_depth: int = 8
    min_samples_split: int = 20
    min_samples_leaf: int = 5
    criterion: str = "entropy"
    tuning_depths: tuple[int, ...] = (2, 4, 6, 8, 10, 12)
    make_plots: bool = True

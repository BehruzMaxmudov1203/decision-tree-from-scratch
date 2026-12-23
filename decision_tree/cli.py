"""Command-line interface for the Adult income decision-tree experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ExperimentConfig
from .experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Train and evaluate a NumPy decision tree on the Adult dataset."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=defaults.data_path,
        help="Path to the Adult CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.output_dir,
        help="Directory for generated plots.",
    )
    parser.add_argument(
        "--test-size", type=float, default=defaults.test_size, help="Fraction of data reserved for testing."
    )
    parser.add_argument(
        "--random-state", type=int, default=defaults.random_state, help="Seed for reproducible sampling."
    )
    parser.add_argument(
        "--sample-size", type=int, default=defaults.sample_size, help="Maximum number of training rows used."
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=defaults.max_depth,
        help="Maximum tree depth used with --no-tuning; otherwise it is selected by cross-validation.",
    )
    parser.add_argument(
        "--tuning-depths",
        type=int,
        nargs="+",
        default=list(defaults.tuning_depths),
        help="Candidate max_depth values compared by cross-validation on the training data.",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=defaults.cv_folds, help="Number of stratified cross-validation folds."
    )
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Skip cross-validation and train with --max-depth directly.",
    )
    parser.add_argument(
        "--min-samples-split",
        type=int,
        default=defaults.min_samples_split,
        help="Minimum rows required to split a node.",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=defaults.min_samples_leaf,
        help="Minimum rows required in each leaf.",
    )
    parser.add_argument(
        "--criterion", choices=("entropy", "gini"), default=defaults.criterion, help="Impurity criterion."
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip visualization generation.")
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=defaults.metrics_path,
        help="Where to write the JSON metrics (default: <output-dir>/metrics.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the experiment, and return a process exit code."""

    args = build_parser().parse_args(argv)
    config = ExperimentConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        sample_size=args.sample_size,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        criterion=args.criterion,
        tuning_depths=tuple(args.tuning_depths),
        tune=not args.no_tuning,
        cv_folds=args.cv_folds,
        make_plots=not args.no_plots,
        metrics_path=args.metrics_path,
    )
    try:
        run_experiment(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0

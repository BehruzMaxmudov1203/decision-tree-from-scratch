from dataclasses import fields

from decision_tree.cli import build_parser
from decision_tree.config import ExperimentConfig

# CLI option name -> ExperimentConfig field name, for options that map one-to-one.
CLI_TO_CONFIG = {
    "data_path": "data_path",
    "output_dir": "output_dir",
    "test_size": "test_size",
    "random_state": "random_state",
    "sample_size": "sample_size",
    "max_depth": "max_depth",
    "min_samples_split": "min_samples_split",
    "min_samples_leaf": "min_samples_leaf",
    "criterion": "criterion",
    "cv_folds": "cv_folds",
    "metrics_path": "metrics_path",
}


def test_cli_defaults_match_experiment_config() -> None:
    args = build_parser().parse_args([])
    defaults = ExperimentConfig()

    config_fields = {field.name for field in fields(ExperimentConfig)}
    for option, config_field in CLI_TO_CONFIG.items():
        assert config_field in config_fields
        assert getattr(args, option) == getattr(defaults, config_field), option
    assert tuple(args.tuning_depths) == defaults.tuning_depths
    assert args.no_plots is (not defaults.make_plots)
    assert args.no_tuning is (not defaults.tune)

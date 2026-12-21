import json
from pathlib import Path

import numpy as np
import pytest

import decision_tree.experiment as experiment
from decision_tree.cli import main
from decision_tree.config import ExperimentConfig
from decision_tree.data import load_adult_data
from decision_tree.metrics import train_test_split_numpy

FNLWGT = 2  # column index of the unique-per-row feature in the synthetic data


def _config(data_path: Path, tmp_path: Path, **overrides) -> ExperimentConfig:
    values = dict(
        data_path=data_path,
        output_dir=tmp_path / "out",
        test_size=0.25,
        random_state=7,
        sample_size=10_000,
        min_samples_split=4,
        min_samples_leaf=2,
        tuning_depths=(1, 2, 3, 4),
        cv_folds=3,
        make_plots=False,
    )
    values.update(overrides)
    return ExperimentConfig(**values)


def test_model_selection_never_sees_test_rows(
    synthetic_adult_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, np.ndarray] = {}
    original = experiment.grid_search_cv

    def spy(X_train, y_train, *args, **kwargs):
        seen["X"] = np.array(X_train, copy=True)
        return original(X_train, y_train, *args, **kwargs)

    monkeypatch.setattr(experiment, "grid_search_cv", spy)
    config = _config(synthetic_adult_csv, tmp_path)
    result = experiment.run_experiment(config)

    X, y, _ = load_adult_data(synthetic_adult_csv, verbose=False)
    _, X_test, _, _ = train_test_split_numpy(X, y, config.test_size, config.random_state)
    test_ids = set(X_test[:, FNLWGT].tolist())
    selection_ids = set(seen["X"][:, FNLWGT].tolist())
    assert selection_ids and test_ids
    assert selection_ids.isdisjoint(test_ids)
    assert len(selection_ids) + len(test_ids) == len(X)
    assert result.best_result["max_depth"] in config.tuning_depths


def test_selected_depth_does_not_depend_on_test_labels(
    synthetic_adult_csv: Path, tmp_path: Path
) -> None:
    config = _config(synthetic_adult_csv, tmp_path)
    reference = experiment.run_experiment(config)

    X, y, _ = load_adult_data(synthetic_adult_csv, verbose=False)
    _, X_test, _, _ = train_test_split_numpy(X, y, config.test_size, config.random_state)
    flipped_ids = set(X_test[:, FNLWGT].astype(int).tolist())

    lines = synthetic_adult_csv.read_text(encoding="utf-8").splitlines(keepends=True)
    flipped_lines = [lines[0]]
    for line in lines[1:]:
        fields = line.rstrip("\n").split(",")
        if int(fields[FNLWGT]) in flipped_ids:
            fields[-1] = "<=50K" if fields[-1] == ">50K" else ">50K"
        flipped_lines.append(",".join(fields) + "\n")
    flipped_csv = tmp_path / "flipped.csv"
    flipped_csv.write_text("".join(flipped_lines), encoding="utf-8")

    flipped = experiment.run_experiment(_config(flipped_csv, tmp_path, output_dir=tmp_path / "flipped"))

    assert flipped.tuning_results == reference.tuning_results
    assert flipped.best_result["max_depth"] == reference.best_result["max_depth"]
    assert flipped.best_result["test_acc"] == pytest.approx(1.0 - reference.best_result["test_acc"])


def test_cli_runs_end_to_end_and_writes_metrics(synthetic_adult_csv: Path, tmp_path: Path) -> None:
    metrics_path = tmp_path / "results" / "metrics.json"

    exit_code = main(
        [
            "--data-path", str(synthetic_adult_csv),
            "--output-dir", str(tmp_path / "plots"),
            "--metrics-path", str(metrics_path),
            "--tuning-depths", "1", "2", "3",
            "--cv-folds", "3",
            "--min-samples-split", "4",
            "--min-samples-leaf", "2",
        ]
    )

    assert exit_code == 0
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert [row["max_depth"] for row in metrics["cv_results"]] == [1, 2, 3]
    assert metrics["selected_params"]["max_depth"] in (1, 2, 3)
    assert metrics["protocol"]["test_set_usage"] == "evaluated once, after model selection"
    assert metrics["dataset"]["file"] == synthetic_adult_csv.name
    assert "/" not in metrics["dataset"]["file"]
    assert 0.0 <= metrics["test_metrics"]["accuracy"] <= 1.0
    for name in ("accuracy_vs_depth", "learning_curve", "confusion_matrix", "decision_tree_viz"):
        assert (tmp_path / "plots" / f"{name}.png").exists()


def test_cli_without_tuning_uses_max_depth(synthetic_adult_csv: Path, tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"

    exit_code = main(
        [
            "--data-path", str(synthetic_adult_csv),
            "--metrics-path", str(metrics_path),
            "--no-plots",
            "--no-tuning",
            "--max-depth", "2",
        ]
    )

    assert exit_code == 0
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["cv_results"] == []
    assert metrics["selected_params"] == {"max_depth": 2}
    assert metrics["final_model"]["depth"] <= 2


def test_cli_reports_missing_data_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--data-path", str(tmp_path / "missing.csv"), "--no-plots"])

    assert exit_code == 1
    assert "Error:" in capsys.readouterr().out

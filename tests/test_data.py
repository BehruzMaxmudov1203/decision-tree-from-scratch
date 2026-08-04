from pathlib import Path

import numpy as np

from decision_tree.data import load_adult_data


def test_load_adult_data_encodes_categories_and_target(tmp_path: Path) -> None:
    dataset = tmp_path / "adult.csv"
    dataset.write_text(
        "age,workclass,fnlwgt,education,education-num,marital-status,occupation,"
        "relationship,race,gender,capital-gain,capital-loss,hours-per-week,"
        "native-country,salary\n"
        "25,Private,100,HS-grad,9,Never-married,Sales,Own-child,White,Male,0,0,40,US,<=50K\n"
        "45,Self-emp,200,Bachelors,13,Married,Exec-managerial,Husband,White,Female,0,0,50,US,>50K\n"
        "35,Private,300,HS-grad,9,Married,Sales,Husband,Black,Male,bad,0,40,US,<=50K\n",
        encoding="utf-8",
    )

    features, target, category_maps = load_adult_data(dataset, verbose=False)

    assert features.shape == (2, 14)
    assert np.array_equal(target, np.array([0, 1]))
    assert set(category_maps[1]) == {"Private", "Self-emp"}
    assert np.isfinite(features).all()


def test_load_adult_data_rejects_unexpected_target(tmp_path: Path) -> None:
    dataset = tmp_path / "adult.csv"
    row = "25,Private,100,HS-grad,9,Never-married,Sales,Own-child,White,Male,0,0,40,US,unknown\n"
    dataset.write_text(
        "age,workclass,fnlwgt,education,education-num,marital-status,occupation,"
        "relationship,race,gender,capital-gain,capital-loss,hours-per-week,"
        "native-country,salary\n" + row,
        encoding="utf-8",
    )

    try:
        load_adult_data(dataset, verbose=False)
    except ValueError as exc:
        assert "Unexpected target" in str(exc)
    else:
        raise AssertionError("Expected an invalid target value to fail")

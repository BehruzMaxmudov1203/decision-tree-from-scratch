from pathlib import Path

import numpy as np
import pytest

HEADER = (
    "age,workclass,fnlwgt,education,education-num,marital-status,occupation,"
    "relationship,race,gender,capital-gain,capital-loss,hours-per-week,"
    "native-country,salary\n"
)


@pytest.fixture
def synthetic_adult_csv(tmp_path: Path) -> Path:
    """A small Adult-format CSV whose fnlwgt column is unique per row."""

    rng = np.random.default_rng(0)
    rows = []
    for index in range(240):
        age = int(rng.integers(18, 70))
        education_num = int(rng.integers(5, 16))
        hours = int(rng.integers(20, 60))
        score = 0.04 * (age - 40) + 0.35 * (education_num - 10) + 0.05 * (hours - 40)
        label = ">50K" if score + rng.normal(0, 0.8) > 0.3 else "<=50K"
        rows.append(
            f"{age},{rng.choice(['Private', 'Self-emp', 'Gov'])},{100_000 + index},"
            f"{rng.choice(['HS-grad', 'Bachelors', 'Masters'])},{education_num},"
            f"{rng.choice(['Married', 'Never-married'])},{rng.choice(['Sales', 'Tech', 'Craft'])},"
            f"{rng.choice(['Husband', 'Wife', 'Own-child'])},{rng.choice(['White', 'Black'])},"
            f"{rng.choice(['Male', 'Female'])},0,0,{hours},United-States,{label}\n"
        )
    path = tmp_path / "adult.csv"
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path

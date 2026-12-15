"""
Prepares the Adult (Census Income) dataset for the Tree environment.

Combines adult.data and adult.test (UCI), drops fnlwgt and education, and writes
5 random splits (seed = split id) of 2,000 training and 10,000 test rows:

- adult/adult_<split>.csv: categorical features as integer codes (see
  categories.json), for node_type: mixed.
- adult_onehot/adult_onehot_<split>.csv: the same rows with one-hot encoded
  categorical features, for the baselines in class_baselines.

Usage: python prepare_adult.py <directory with adult.data and adult.test>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]
N_TRAIN, N_TEST = 2000, 10000


def main(raw_dir: Path):
    out = Path(__file__).resolve().parent
    out_onehot = out.parent / "adult_onehot"
    out_onehot.mkdir(exist_ok=True)

    kwargs = dict(header=None, names=COLUMNS, skipinitialspace=True)
    df = pd.concat(
        [
            pd.read_csv(raw_dir / "adult.data", **kwargs),
            pd.read_csv(raw_dir / "adult.test", skiprows=1, **kwargs),
        ],
        ignore_index=True,
    )
    assert len(df) == 48842 and not df.isna().any().any()
    label = df["income"].str.rstrip(".")
    assert set(label) == {"<=50K", ">50K"}
    y = (label == ">50K").astype(int)

    # "?" (missing) is kept as a category
    categories = {c: sorted(df[c].unique()) for c in CATEGORICAL}
    codes = pd.DataFrame(
        {c: df[c].map({v: i for i, v in enumerate(categories[c])}) for c in CATEGORICAL}
    )
    onehot = pd.get_dummies(df[CATEGORICAL], prefix_sep="=", dtype=int)
    (out / "categories.json").write_text(json.dumps(categories, indent=2) + "\n")

    for split in range(1, 6):
        rows = np.random.default_rng(split).permutation(len(df))[: N_TRAIN + N_TEST]
        for features, path in (
            (codes, out / f"adult_{split}.csv"),
            (onehot, out_onehot / f"adult_onehot_{split}.csv"),
        ):
            data = pd.concat([df[NUMERIC], features], axis=1).iloc[rows].copy()
            data["class"] = y.iloc[rows]
            data["Split"] = ["train"] * N_TRAIN + ["test"] * N_TEST
            data.to_csv(path, index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

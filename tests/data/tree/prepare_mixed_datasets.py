"""
Prepares three mixed (numeric + categorical) binary classification datasets for
the Tree environment, in the same format as adult/:

- covertype: OpenML 44159, from the Grinsztajn et al. (2022) categorical
  classification benchmark (already balanced). The one-hot columns
  Soil_Type1..40 and Wilderness_Area1..4 are merged back into two categorical
  features, soil_type and wilderness_area (each row has exactly one of each).
- albert: OpenML 45035, from the same benchmark (already balanced), used as is.
- bank: UCI Bank Marketing (bank-full.csv), balanced by subsampling as in
  Grinsztajn et al. The column duration is dropped: it is only known after the
  call, so it leaks the label (see bank-names.txt).

For each dataset and split (seed = split id), the training and test rows are
drawn without overlap, with the same number of rows of each class: 2,000
training and 10,000 test rows (8,000 for bank, which has 5,289 positive rows).
Three versions of each split are written:

- <name>/<name>_<split>.csv: categorical features as integer codes (see
  categories.json), for node_type: mixed;
- <name>_onehot/<name>_onehot_<split>.csv: one-hot encoded categorical features,
  for the baselines in class_baselines;
- <name>_quantile/<name>_quantile_<split>.csv: numeric features replaced by
  their quantile in the training rows (sklearn QuantileTransformer,
  n_quantiles=1000, fitted on the training rows only), as for credit_quantile.

Usage (needs pandas with pyarrow, and scikit-learn):
    python prepare_mixed_datasets.py <raw directory>
where the raw directory holds covertype.pq and albert.pq (the OpenML parquet
files of datasets 44159 and 45035) and bank-full.csv (from the UCI archive).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

N_TRAIN = 2000


def load_covertype(raw: Path):
    df = pd.read_parquet(raw / "covertype.pq")
    numeric = list(df.columns[:10])
    soil = [c for c in df.columns if c.startswith("Soil_Type")]
    wild = [c for c in df.columns if c.startswith("Wilderness_Area")]
    S, W = df[soil].astype(int), df[wild].astype(int)
    assert (S.sum(axis=1) == 1).all() and (W.sum(axis=1) == 1).all()
    X = df[numeric].astype(float).copy()
    X["wilderness_area"] = W.idxmax(axis=1).str.replace("Wilderness_Area", "area")
    X["soil_type"] = S.idxmax(axis=1).str.replace("Soil_Type", "soil")
    y = (df["class"].astype(str) == "2").astype(int)
    return X, y, numeric, ["wilderness_area", "soil_type"], 10000


def load_albert(raw: Path):
    df = pd.read_parquet(raw / "albert.pq")
    categorical = [
        c for c in df.columns if c != "class" and str(df[c].dtype) == "category"
    ]
    numeric = [c for c in df.columns if c not in categorical and c != "class"]
    X = df[numeric].astype(float).copy()
    for c in categorical:
        X[c] = df[c].astype(int)
    y = df["class"].astype(int)
    return X, y, numeric, categorical, 10000


def load_bank(raw: Path):
    df = pd.read_csv(raw / "bank-full.csv", sep=";")
    assert len(df) == 45211
    numeric = ["age", "balance", "day", "campaign", "pdays", "previous"]
    categorical = [
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "poutcome",
    ]
    X = df[numeric].astype(float).copy()
    for c in categorical:
        X[c] = df[c]  # "unknown" is kept as a category
    y = (df["y"] == "yes").astype(int)
    return X, y, numeric, categorical, 8000


def balanced_rows(y: pd.Series, n_train: int, n_test: int, seed: int):
    """Training then test row positions, half of each class, no overlap."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y.values == c))
        assert len(idx) >= (n_train + n_test) // 2
        train.append(idx[: n_train // 2])
        test.append(idx[n_train // 2 : (n_train + n_test) // 2])
    return rng.permutation(np.concatenate(train)), rng.permutation(np.concatenate(test))


def write(name: str, out_root: Path, X, y, numeric, categorical, n_test):
    dirs = {
        v: out_root / (name if v == "" else f"{name}_{v}")
        for v in ("", "onehot", "quantile")
    }
    for d in dirs.values():
        d.mkdir(exist_ok=True)
    categories = {c: sorted(X[c].unique().tolist()) for c in categorical}
    codes = pd.DataFrame(
        {c: X[c].map({v: i for i, v in enumerate(categories[c])}) for c in categorical}
    )
    onehot = pd.get_dummies(X[categorical].astype(str), prefix_sep="=", dtype=int)
    (dirs[""] / "categories.json").write_text(
        json.dumps(
            {c: [str(v) for v in vals] for c, vals in categories.items()}, indent=2
        )
        + "\n"
    )
    for split in range(1, 6):
        train, test = balanced_rows(y, N_TRAIN, n_test, split)
        rows = np.concatenate([train, test])
        tags = ["train"] * len(train) + ["test"] * len(test)
        num = X[numeric].iloc[rows].reset_index(drop=True)
        qt = QuantileTransformer(n_quantiles=1000, random_state=0)
        qt.fit(num.iloc[: len(train)])
        num_q = pd.DataFrame(qt.transform(num), columns=numeric)
        for version, num_part, cat_part in (
            ("", num, codes),
            ("onehot", num, onehot),
            ("quantile", num_q, codes),
        ):
            data = pd.concat(
                [num_part, cat_part.iloc[rows].reset_index(drop=True)], axis=1
            )
            data["class"] = y.iloc[rows].values
            data["Split"] = tags
            stem = name if version == "" else f"{name}_{version}"
            data.to_csv(dirs[version] / f"{stem}_{split}.csv", index=False)


def main(raw: Path):
    out_root = Path(__file__).resolve().parent
    for name, loader in (
        ("covertype", load_covertype),
        ("albert", load_albert),
        ("bank", load_bank),
    ):
        X, y, numeric, categorical, n_test = loader(raw)
        write(name, out_root, X, y, numeric, categorical, n_test)
        print(name, "numeric:", numeric, "categorical:", categorical)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

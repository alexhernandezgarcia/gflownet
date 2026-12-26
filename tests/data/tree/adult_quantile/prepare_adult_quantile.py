"""
Builds adult_quantile from adult: the numeric features are replaced by their
quantile in the training rows of each split, as for credit_quantile
(sklearn QuantileTransformer, n_quantiles=1000, fitted on the training rows
only). The categorical features, the class and the Split column are unchanged.

Run from the repository root:
    python tests/data/tree/adult_quantile/prepare_adult_quantile.py
"""

import shutil
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import QuantileTransformer

NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
SRC = Path("tests/data/tree/adult")
DST = Path("tests/data/tree/adult_quantile")

for split in range(1, 6):
    df = pd.read_csv(SRC / f"adult_{split}.csv")
    train = df["Split"] == "train"
    qt = QuantileTransformer(n_quantiles=1000, random_state=0)
    qt.fit(df.loc[train, NUMERIC])
    df[NUMERIC] = qt.transform(df[NUMERIC])
    df.to_csv(DST / f"adult_quantile_{split}.csv", index=False)
shutil.copy(SRC / "categories.json", DST / "categories.json")

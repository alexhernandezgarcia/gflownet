"""
Synthetic classification datasets with numeric AND categorical features and a
known generating rule, to test mixed nodes (``node_type="mixed"``) in the Tree
environment.

Features :
    color:  categorical, 4 categories (red=0, blue=1, green=2, yellow=3)
    age:    numeric, integers 20..80
    size:   categorical, 3 categories, noise in dataset (drawn at random)
    income: numeric, floats in [0, 1), pure noise in every dataset (drawn at random)


Datasets (one label rule each, plus a fraction of flipped labels):
    mixed_numeric: y = 1 iff age <= 50
        One numeric split.
        Checks that the numeric path works and that the
        categorical features are not used when they carry no signal.

    mixed_subset:  y = 1 iff color in {red, green}
        One subset split, as cat_subset in synthetic_cat, but with numeric
        noise features that must not be used.

    mixed_depth2:  y = 1 iff color in {red, green} and age <= 50
        Needs a depth-2 tree with one split of each type.


Numeric columns are min-max scaled on the training rows when the Tree is
created (``Tree.__init__``); the categorical columns keep their codes.

The training rows always contain age 20 and age 80
(checked below), so ``age <= 50`` becomes ``x <= 0.5`` after scaling, which is
one of the discrete thresholds 0.1, 0.2, ..., 0.9 used with ``n_thresholds: 9``.


We run 5 seeds per dataset

Output: ``<name>_<seed>.csv`` for seeds 1-5 with columns
``color, age, size, income, class, Split`` (80/20 stratified train/test
split), the layout expected by ``Tree._load_dataset`` from tree.py. The files are written
to ``tests/data/tree/synthetic_mixed/``, wherever the script is run from:
    python scripts/tree/dataset_generators/prepare_synthetic_mixed.py

Train with (categorical columns must be given explicitly as a categorical col is stored as integer codes, and some numeric columns are integers too )
    python train.py +experiments=tree/mixed_classification_tree \
      env.data_path=$PWD/tests/data/tree/synthetic_mixed/mixed_depth2_1.csv \
      "env.node_kwargs.categorical_features=[color,size]" hydra.job.chdir=True
(hydra.job.chdir=True writes the samples into the run folder instead of
samples/ at the repository root; the data path must then be absolute.)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

OUT_DIR = (
    Path(__file__).resolve().parents[3] / "tests" / "data" / "tree" / "synthetic_mixed"
)


AGE_MIN, AGE_MAX, AGE_CUT = 20, 80, 50


def make_features(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "color": rng.integers(0, 4, n_samples),
            "age": rng.integers(AGE_MIN, AGE_MAX + 1, n_samples),
            "size": rng.integers(0, 3, n_samples),
            "income": rng.random(n_samples).round(4),
        }
    )


def make_rules(X: pd.DataFrame) -> dict:
    young = X["age"] <= AGE_CUT
    red_or_green = X["color"].isin([0, 2])
    return {
        "mixed_numeric": young,
        "mixed_subset": red_or_green,
        "mixed_depth2": red_or_green & young,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    X = make_features(args.n_samples, rng)
    for name, rule in make_rules(X).items():
        y = rule.astype(int).to_numpy()
        # Label noise: flip a random fraction of the labels
        flip = rng.random(args.n_samples) < args.noise
        y[flip] = 1 - y[flip]
        for seed in args.seeds:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=args.test_size, random_state=seed
            )
            train_idx, test_idx = next(sss.split(X, y))
            train_ages = X["age"].iloc[train_idx]
            # The scaler is fitted on the training rows: without both ends of
            # the age range there, age <= 50 would not map to x <= 0.5.
            assert (
                train_ages.min() == AGE_MIN and train_ages.max() == AGE_MAX
            ), f"{name}_{seed}: training rows miss age {AGE_MIN} or {AGE_MAX}"
            df = pd.concat(
                [
                    X.iloc[train_idx].assign(
                        **{"class": y[train_idx], "Split": "train"}
                    ),
                    X.iloc[test_idx].assign(**{"class": y[test_idx], "Split": "test"}),
                ],
                ignore_index=True,
            )
            df.to_csv(OUT_DIR / f"{name}_{seed}.csv", index=False)
        print(
            f"{name}: {args.n_samples} samples, {flip.sum()} labels flipped, "
            f"P(y=1) = {y.mean():.2f}"
        )


if __name__ == "__main__":
    main()

"""
Synthetic classification dataset with numeric and categorical features whose
true tree has depth 4, to compare training objectives (e.g. TB vs FL) on deeper
trees with mixed nodes (``node_type="mixed"``).

Features (independent and uniform):
    color:  categorical, 4 categories (red=0, blue=1, green=2, yellow=3)
    region: categorical, 3 categories
    age:    numeric, integers 20..80
    score:  numeric, integers 0..100
    size:   categorical, 3 categories, pure noise
    income: numeric, floats in [0, 1), pure noise

True tree (6 internal nodes, depth 4; numeric thresholds after min-max scaling):

    age <= 0.5 ?
    |- yes: color in {0, 2} ?
    |   |- yes: score <= 0.3 ?
    |   |   |- yes: 1
    |   |   |- no:  region in {0} ? -> 1 / 0
    |   |- no: 0
    |- no:  region in {0} ?
        |- yes: 0
        |- no:  score <= 0.7 ? -> 0 / 1

The training rows always contain the extreme values of age (20, 80) and score
(0, 100) (checked below), so the cuts 50, 30 and 70 map exactly to the
discrete thresholds 0.5, 0.3 and 0.7 used with ``n_thresholds: 9``.

Output: ``mixed_deep_<seed>.csv`` for the given seeds, with columns
``color, region, age, score, size, income, class, Split`` (stratified 80/20
train/test split), written to ``tests/data/tree/synthetic_mixed_deep/``:
    python scripts/tree/dataset_generators/prepare_synthetic_mixed_deep.py

Train with:
    python train.py +experiments=tree/mixed_classification_tree \
      env.data_path=$PWD/tests/data/tree/synthetic_mixed_deep/mixed_deep_1.csv \
      "env.node_kwargs.categorical_features=[color,region,size]" \
      env.max_depth=4 hydra.job.chdir=True
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

OUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "data"
    / "tree"
    / "synthetic_mixed_deep"
)


def make_features(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "color": rng.integers(0, 4, n_samples),
            "region": rng.integers(0, 3, n_samples),
            "age": rng.integers(20, 81, n_samples),
            "score": rng.integers(0, 101, n_samples),
            "size": rng.integers(0, 3, n_samples),
            "income": rng.random(n_samples).round(4),
        }
    )


def true_rule(X: pd.DataFrame) -> np.ndarray:
    young = X["age"] <= 50
    red_or_green = X["color"].isin([0, 2])
    region0 = X["region"] == 0
    low = X["score"] <= 30
    high = X["score"] > 70
    left = red_or_green & (low | region0)
    right = ~region0 & high
    return np.where(young, left, right).astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    X = make_features(args.n_samples, rng)
    y_true = true_rule(X)
    y = y_true.copy()
    flip = rng.random(args.n_samples) < args.noise
    y[flip] = 1 - y[flip]
    for seed in args.seeds:
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=args.test_size, random_state=seed
        )
        train_idx, test_idx = next(sss.split(X, y))
        tr = X.iloc[train_idx]
        # The scaler is fitted on the training rows: without the extreme
        # values there, the cuts would not map to the discrete thresholds.
        assert tr["age"].min() == 20 and tr["age"].max() == 80, seed
        assert tr["score"].min() == 0 and tr["score"].max() == 100, seed
        df = pd.concat(
            [
                tr.assign(**{"class": y[train_idx], "Split": "train"}),
                X.iloc[test_idx].assign(**{"class": y[test_idx], "Split": "test"}),
            ],
            ignore_index=True,
        )
        df.to_csv(OUT_DIR / f"mixed_deep_{seed}.csv", index=False)
        print(
            f"mixed_deep_{seed}: true rule accuracy "
            f"train {np.mean(y_true[train_idx] == y[train_idx]):.3f}, "
            f"test {np.mean(y_true[test_idx] == y[test_idx]):.3f}"
        )
    print(
        f"{args.n_samples} samples, {flip.sum()} labels flipped, P(y=1) = {y.mean():.2f}"
    )


if __name__ == "__main__":
    main()

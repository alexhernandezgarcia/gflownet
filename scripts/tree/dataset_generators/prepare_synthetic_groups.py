"""
Synthetic mixed dataset where groups of categories decide the label, to test
categorical subset splits against one-hot encoding.

Features:
- c1, c2: categorical, 2g levels each (integer codes 0..2g-1);
- x1: numeric, uniform in [0, 1];
- distractors without signal: x2, x3 (numeric, uniform) and c3 (categorical,
  10 levels).

Label, with A and B two subsets of g of the 2g levels of c1 and c2 (half of
the levels, drawn once per g):

    y = 1  if (c1 in A and x1 > 0.5) or (c1 not in A and c2 in B)
then 10% of the labels are flipped at random, so the best possible accuracy is
90% and the classes are balanced (half of the levels in each group).

With subset splits, the rule is a depth-2 tree (c1 in A?, then x1 > 0.5 or
c2 in B). With one-hot features, each level of A or B needs its own split, so
for large groups a depth-4 tree cannot represent it. The group size g (2, 4
or 8, so 4, 8 or 16 levels) controls how much subset splits should matter.

For each g, 5 splits (seed = split id) of 2,000 training and 10,000 test rows,
balanced by class, are written as:
- groups_g<g>/groups_g<g>_<split>.csv: categorical features as codes, for
  node_type: mixed;
- groups_g<g>_onehot/groups_g<g>_onehot_<split>.csv: one-hot categorical
  features, for the baselines and the one-hot GFlowNet runs.
The groups A and B are saved in groups_g<g>/groups.json.

Usage: python scripts/tree/dataset_generators/prepare_synthetic_groups.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT_ROOT = Path(__file__).resolve().parents[3] / "tests" / "data" / "tree"
N_NOISE_LEVELS = 10
N_TRAIN, N_TEST, NOISE = 2000, 10000, 0.1
GROUP_SIZES = (2, 4, 8)
CATEGORICAL = ["c1", "c2", "c3"]


def generate(n: int, n_levels: int, A, B, rng: np.random.Generator):
    df = pd.DataFrame(
        {
            "x1": rng.random(n),
            "x2": rng.random(n),
            "x3": rng.random(n),
            "c1": rng.integers(n_levels, size=n),
            "c2": rng.integers(n_levels, size=n),
            "c3": rng.integers(N_NOISE_LEVELS, size=n),
        }
    )
    in_a, in_b = df["c1"].isin(A), df["c2"].isin(B)
    y = np.where(in_a, df["x1"] > 0.5, in_b).astype(int)
    flip = rng.random(n) < NOISE
    df["class"] = np.where(flip, 1 - y, y)
    df["true_class"] = y
    return df


def balanced(df: pd.DataFrame, n: int, rng: np.random.Generator):
    parts = [
        df[df["class"] == c].sample(n // 2, random_state=int(rng.integers(2**31)))
        for c in (0, 1)
    ]
    return pd.concat(parts).sample(frac=1, random_state=int(rng.integers(2**31)))


def main():
    root = OUT_ROOT
    for g in GROUP_SIZES:
        name = f"groups_g{g}"
        out, out_oh = root / name, root / f"{name}_onehot"
        out.mkdir(exist_ok=True)
        out_oh.mkdir(exist_ok=True)
        rng = np.random.default_rng(1000 + g)
        A = np.sort(rng.choice(2 * g, g, replace=False))
        B = np.sort(rng.choice(2 * g, g, replace=False))
        (out / "groups.json").write_text(
            json.dumps({"A (c1)": A.tolist(), "B (c2)": B.tolist()}) + "\n"
        )
        for split in range(1, 6):
            rng = np.random.default_rng(100 * g + split)
            pool = generate(4 * (N_TRAIN + N_TEST), 2 * g, A, B, rng)
            train = balanced(pool.iloc[: 2 * N_TRAIN], N_TRAIN, rng)
            test = balanced(pool.iloc[2 * N_TRAIN :], N_TEST, rng)
            data = pd.concat([train, test], ignore_index=True)
            data["Split"] = ["train"] * N_TRAIN + ["test"] * N_TEST
            data = data.drop(columns="true_class")
            data.to_csv(out / f"{name}_{split}.csv", index=False)
            onehot = pd.get_dummies(
                data[CATEGORICAL].astype(str), prefix_sep="=", dtype=int
            )
            pd.concat(
                [data[["x1", "x2", "x3"]], onehot, data[["class", "Split"]]], axis=1
            ).to_csv(out_oh / f"{name}_onehot_{split}.csv", index=False)
        print(name, "A =", A.tolist(), "B =", B.tolist())


if __name__ == "__main__":
    main()

"""
Datasets for the distribution check: one random depth-2 true tree per dataset
(as in DAG-GFlowNet's exact-posterior check, where each dataset has its own
randomly drawn ground-truth model), and only 100 training rows, so that the
exact posterior is spread over many trees.

Features (as in prepare_synthetic_groups.py): x1, x2, x3 numeric
uniform in [0, 1]; c1, c2 categorical with 2g levels; c3 categorical, 10 levels.

True tree of dataset (g, s), drawn with seed 10000 + 100 g + s:
- root: categorical feature r in {c1, c2}, "r in A", A a random half of its levels;
- A side: numeric feature u in {x1, x2, x3}, cut t ~ U[0.3, 0.7]; y = 1 if
  u > t, or if u <= t (direction drawn at random);
- other side: the other one of c1, c2, "in B", B a random half of its levels.
Then 10% of the labels are flipped (the true tree and several close
alternatives all explain the data reasonably well). 100 training rows and
10,000 test rows, i.i.d. (no class balancing).

Writes tests/data/tree/groups_g<g>_rand/groups_g<g>_rand_<s>.csv (s = 1..10,
format of the groups datasets, categorical codes for node_type: mixed),
truth.json (the true tree of each s) and md5.txt in the same folder.
Refuses to overwrite existing files: if the folder already exists, it stops
with an error.

Small-space variant (--small): g = 2 and c3 with 3 levels (seed 20000 + 100 g + s),
written to groups_g2_small/, to be trained with 8 thresholds per numeric feature,
so that the depth-2 space has a few 10^4 trees (as DAG-GFlowNet's 29,281 DAGs).

Usage: python scripts/tree/dataset_generators/make_random_trees.py [--small]
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / "tests" / "data" / "tree"
N_TRAIN, N_TEST, NOISE, N_NOISE_LEVELS = 100, 10000, 0.1, 10
GROUP_SIZES, SEEDS = (2, 8), range(1, 11)


def draw_tree(g, rng):
    root = str(rng.choice(["c1", "c2"]))
    other = "c2" if root == "c1" else "c1"
    return dict(
        root=root,
        A=sorted(rng.choice(2 * g, g, replace=False).tolist()),
        numeric=str(rng.choice(["x1", "x2", "x3"])),
        cut=float(rng.uniform(0.3, 0.7)),
        y1_if_above=bool(rng.random() < 0.5),
        other=other,
        B=sorted(rng.choice(2 * g, g, replace=False).tolist()),
    )


def generate(n, g, tree, rng, c3_levels=N_NOISE_LEVELS):
    df = pd.DataFrame(
        {
            "x1": rng.random(n),
            "x2": rng.random(n),
            "x3": rng.random(n),
            "c1": rng.integers(2 * g, size=n),
            "c2": rng.integers(2 * g, size=n),
            "c3": rng.integers(c3_levels, size=n),
        }
    )
    above = df[tree["numeric"]] > tree["cut"]
    num = above if tree["y1_if_above"] else ~above
    y = np.where(
        df[tree["root"]].isin(tree["A"]), num, df[tree["other"]].isin(tree["B"])
    )
    flip = rng.random(n) < NOISE
    df["class"] = np.where(flip, 1 - y, y).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    small = ap.parse_args().small
    for g in (2,) if small else GROUP_SIZES:
        name = f"groups_g{g}_small" if small else f"groups_g{g}_rand"
        out = ROOT / name
        out.mkdir(exist_ok=False)
        truth, md5 = {}, []
        for s in SEEDS:
            rng = np.random.default_rng((20000 if small else 10000) + 100 * g + s)
            tree = draw_tree(g, rng)
            data = generate(
                N_TRAIN + N_TEST, g, tree, rng, 3 if small else N_NOISE_LEVELS
            )
            data["Split"] = ["train"] * N_TRAIN + ["test"] * N_TEST
            path = out / f"{name}_{s}.csv"
            data.to_csv(path, index=False)
            truth[s] = tree
            md5.append(
                f"{hashlib.md5(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT.parents[2])}"
            )
            print(name, s, tree)
        (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
        (out / "md5.txt").write_text("\n".join(md5) + "\n")


if __name__ == "__main__":
    main()

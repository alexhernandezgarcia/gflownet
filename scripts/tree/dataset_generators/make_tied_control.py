"""
The tied and control datasets of the exact-target check.

This check computes which distribution each threshold mode
(grid, quantile grid, data, cube) asks the GFlowNet to learn, and compares it
with the exact posterior over trees. This needs every tree of depth <= 2 to be
enumerated, so the datasets are small: 100 rows and 3 features.

tied: features with many repeated values, where the threshold modes differ.

- x_bin: binary, P(x_bin = 1) = 0.4. Only two distinct values, so a single
  useful split (between 0 and 1).
- x_cnt: a count, 0 with probability 0.7, otherwise drawn from a geometric
  distribution (p = 0.3), so 1, 2, 3, ... with a long tail (seed 0: 64 zeros,
  max of x_cnt is 14).
- x_cont: uniform in [0, 1], all values distinct. It does not enter the rule.
- Rule: y = 1 if x_cnt > 0, otherwise y = x_bin. The best tree splits x_cnt
  between 0 and 1, then splits the rows with x_cnt = 0 on x_bin:

            x_cnt > 0 ?
           /          \
         yes           no
        y = 1      x_bin = 1 ?
                    /       \
                  yes        no
                 y = 1      y = 0

How a row is made, step by step: draw its features (x_bin, x_cnt, x_cont),
put it through the tree above to get its label y, then flip y with
probability 0.1 (noise). The true tree is fixed by hand (it is the rule
above), so it is the same for every seed and is not saved to a file.

Why the ties matter (numbers for seed 0, 9 thresholds):

- Min-max grid: x_cnt is divided by its maximum (14), so the thresholds are
  1.4, 2.8, ..., 12.6 in counts. The smallest one already puts 0 and 1 on the
  same side: the split 0 vs >= 1 cannot be made, and the best tree is missing
  from the target (missing mass). Also, 11.2 and 12.6 both fall between 10 and
  14 and give the same split, so trees using it are counted twice: two
  different trees for the GFlowNet, but the same functional tree (bias because
  the number of copies depends on where the grid points happen to fall).

- Quantile grid: the 64 zeros all get the same rank and fill the bottom 64%,
  so the thresholds 0.1 to 0.6 all give the split 0 vs >= 1. The best split
  exists but appears 6 times, so trees using it get about 6 times their share
  (bias).

- Data mode: thresholds are the midpoints between the values present
  (0.5, 1.5, ...), so 0 vs >= 1 exists and every split appears exactly once.

- Cube mode: the threshold is continuous, anywhere in the node's range, so
  every split exists (any threshold between 0 and 1 gives 0 vs >= 1). A split
  is weighted by the width of its gap on the scaled axis, not counted once:
  with min-max scaling, 0 vs >= 1 has width 1/14 and <= 10 vs 14 has 4/14.
  The widths of one feature add up to 1, so all features get the same total
  weight (close to the Chipman prior), but within a feature, wide gaps are
  favoured. Masking (drawing the threshold inside the node's range) only
  removes empty splits.

control: no repeated values, so every threshold gives a different split and
the threshold modes should agree.

- x1, x2, x3: uniform in [0, 1], all values distinct.
- Rule: y = 1 if x1 > 0.37, otherwise y = 1 if x2 > 0.63. x3 is noise:

            x1 > 0.37 ?
           /          \
         yes           no
        y = 1      x2 > 0.63 ?
                    /       \
                  yes        no
                 y = 1      y = 0

- Because all values are different, no two thresholds fall in the same gap
  (seed 0, x1: the 9 min-max thresholds send 12, 20, 23, 30, 43, 53, 62, 71
  and 86 rows left). So at the root nothing is counted twice: every
  functional tree is built exactly once.
- The small bias left for the grid modes (Table 1: 0.08 min-max, 0.05
  quantile, vs 0.25 and 0.27 on tied) comes from depth 2: inside a child
  node, a threshold can fall outside the rows that reached it and send them
  all to one side, so several thresholds give the same tree. Per-node
  masking removes it. If a mode does badly on tied but not on control, the
  problem comes from the ties.

In both datasets, 10% of the labels are flipped at random after the rule is
applied, so the posterior is not concentrated on a single tree. Seed s gives
dataset s; Table 1 uses seeds 0-9 with 100 rows.

Output: tests/data/tree/tied/tied_<seed>.csv and
tests/data/tree/control/control_<seed>.csv, with the feature columns, class
and Split. All rows are train, since the check only uses the posterior on the
training data and no test set.

Usage: python scripts/tree/dataset_generators/make_tied_control.py
    [--seeds 0 1 ...] [--n-rows 100]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_ROOT = Path(__file__).resolve().parents[3] / "tests" / "data" / "tree"


def make_tied(seed, n=100):
    """x_bin binary, x_cnt a count with ~70% zeros, x_cont continuous."""
    rng = np.random.default_rng(seed)
    x_bin = rng.binomial(1, 0.4, n).astype(float)
    x_cnt = np.where(rng.random(n) < 0.7, 0, rng.geometric(0.3, n)).astype(float)
    x_cont = rng.uniform(0, 1, n)
    y = np.where(x_cnt > 0, 1, x_bin).astype(int)
    flip = rng.random(n) < 0.1
    y[flip] = 1 - y[flip]
    return np.column_stack([x_bin, x_cnt, x_cont]), y, ["x_bin", "x_cnt", "x_cont"]


def make_control(seed, n=100):
    """Three continuous uniform features, no ties."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 3))
    y = np.where(X[:, 0] <= 0.37, (X[:, 1] > 0.63).astype(int), 1)
    flip = rng.random(n) < 0.1
    y[flip] = 1 - y[flip]
    return X, y, ["x1", "x2", "x3"]


def to_frame(X, y, names):
    df = pd.DataFrame(X, columns=names)
    df["class"] = y
    df["Split"] = "train"
    return df


def main(seeds, n_rows, out_root=OUT_ROOT):
    for name, maker in (("tied", make_tied), ("control", make_control)):
        out = Path(out_root) / name
        out.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            to_frame(*maker(seed, n_rows)).to_csv(
                out / f"{name}_{seed}.csv", index=False
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-rows", type=int, default=100)
    args = parser.parse_args()
    main(args.seeds, args.n_rows)

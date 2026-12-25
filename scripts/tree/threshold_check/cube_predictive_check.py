"""
Test-set predictions of the exact posteriors behind the threshold modes. No
training: every tree of depth <= 2 is enumerated, as in threshold_target_check.py.

The question: two thresholds in the same gap between training values build the
same tree on the training data, but they predict differently for a test point
that falls in the gap. Does the cube's way of handling this help on test data?

A tree is chosen in two steps, and each step has two options:

- which split (weighting):
    split   every split (gap between two consecutive values of the node's
            rows) has the same prior weight: the posterior over functional
            trees is proportional to R. This is the data mode and the
            reference of Table 1.
    gap     each split is weighted by the width of its gap relative to the
            range of the node's rows: proportional to R times the gap widths.
            This is the masked cube (cubemask in cube_target_check.py). The
            widths of one feature sum to 1, so each feature gets the same
            total weight.
    chipman each split is weighted by 1 / (number of splits of its feature at
            the node), as in the prior of Chipman, George and McCulloch
            (1998): choose the feature, then a split of that feature
            uniformly. Each feature again gets the same total weight.
- where in the gap (placement):
    mid     the threshold is the middle of the gap, as with data thresholds.
    uniform the threshold is uniform over the gap, as in the cube, so a test
            point inside the gap goes left with probability
            (b - x) / (b - a).

So gap + uniform is the masked cube, split + mid is the data mode (all
midpoints, no cap), and split + uniform is the cube with the reward divided by
the gap widths. gap + mid separates the effect of the weighting from the
effect of the placement.

The posterior predictive is exact: at each leaf, P(y = 1) = (n_1 + alpha) /
(n + 2 alpha), averaged over every tree with its posterior weight and over
the thresholds. Reward as in threshold_target_check.py (Dirichlet-multinomial
with alpha = 0.1, node_count prior -(log 4 + log F) per internal node).

Reported per dataset, seed, scaling and method: test NLL, Brier score and
accuracy. The labels are a deterministic rule with 10% flipped, so the best
possible NLL is the entropy of a 0.1 flip, 0.325.

Usage (from the gflownet-lib root, in its environment):
    PYTHONPATH=. python scripts/tree/threshold_check/cube_predictive_check.py
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dataset_generators"))
from make_tied_control import make_control, make_tied  # noqa: E402

ALPHA = 0.1
FLIP = 0.1
METHODS = [
    ("split", "mid"),
    ("split", "uniform"),
    ("gap", "mid"),
    ("gap", "uniform"),
    ("chipman", "mid"),
    ("chipman", "uniform"),
]


def fit_scale(X_train, X_test, kind):
    """Scales fitted on the training rows, applied to both sets."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    if kind == "quantile":
        qt = QuantileTransformer(n_quantiles=len(X_train), random_state=0)
        X_train, X_test = qt.fit_transform(X_train), qt.transform(X_test)
    mm = MinMaxScaler().fit(X_train)
    return mm.transform(X_train), mm.transform(X_test)


class Predictive:
    """Exact posterior predictive over trees of depth <= 2 with masked splits."""

    def __init__(self, X, y, X_test, weighting, placement):
        self.X = X
        self.y = np.asarray(y, dtype=int)
        self.X_test = X_test
        self.weighting = weighting
        self.placement = placement
        self.n_features = X.shape[1]
        self.log_prior_node = -(math.log(4) + math.log(self.n_features))
        a = np.full(2, ALPHA)
        self.log_b_alpha = gammaln(a).sum() - gammaln(a.sum())

    def leaf(self, rows):
        """(log marginal likelihood, P(y = 1)) of a leaf with these rows."""
        n1 = int(self.y[rows].sum())
        counts = np.array([len(rows) - n1, n1]) + ALPHA
        loglik = gammaln(counts).sum() - gammaln(counts.sum()) - self.log_b_alpha
        return loglik, (n1 + ALPHA) / (len(rows) + 2 * ALPHA)

    def splits(self, rows):
        """
        Yields (left_rows, right_rows, log_weight, p_left) for every split of a
        node with these rows that sends rows to both sides; p_left is the
        probability that each test point goes left.
        """
        for f in range(self.n_features):
            vals = self.X[rows, f]
            w = np.unique(vals)
            if len(w) < 2:
                continue
            span = w[-1] - w[0]
            x = self.X_test[:, f]
            for j in range(1, len(w)):
                a, b = w[j - 1], w[j]
                go_left = vals <= a
                if self.weighting == "split":
                    log_w = 0.0
                elif self.weighting == "gap":
                    log_w = math.log((b - a) / span)
                else:
                    log_w = -math.log(len(w) - 1)
                if self.placement == "mid":
                    p_left = (x <= (a + b) / 2).astype(float)
                else:
                    p_left = np.clip((b - x) / (b - a), 0.0, 1.0)
                yield rows[go_left], rows[~go_left], log_w, p_left

    def subtree(self, rows, depth, allow_leaf=True):
        """
        (log Z, P(y = 1) for each test point) of the subtrees rooted at a node
        with these rows, Z being the sum of their weights.
        """
        log_w, preds = [], []
        if allow_leaf:
            loglik, p_leaf = self.leaf(rows)
            log_w.append(loglik)
            preds.append(np.full(len(self.X_test), p_leaf))
        if depth > 0:
            for left, right, lw, p_left in self.splits(rows):
                lz_l, p_l = self.subtree(left, depth - 1)
                lz_r, p_r = self.subtree(right, depth - 1)
                log_w.append(self.log_prior_node + lw + lz_l + lz_r)
                preds.append(p_left * p_l + (1 - p_left) * p_r)
        log_w = np.array(log_w)
        log_z = logsumexp(log_w)
        return log_z, np.exp(log_w - log_z) @ np.array(preds)

    def predict(self, max_depth=2):
        """The root is always split, as in the Tree env and in
        threshold_target_check.py: the single-leaf tree is left out."""
        return self.subtree(np.arange(len(self.y)), max_depth, allow_leaf=False)[1]


def scores(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    brier = np.mean((p - y) ** 2)
    acc = np.mean((p > 0.5) == y)
    return nll, brier, acc


def run(n_seeds, n_train, n_test, out=None):
    rows = []
    for dataset, maker in (("tied", make_tied), ("control", make_control)):
        for seed in range(n_seeds):
            X_tr, y_tr, _ = maker(seed, n_train)
            X_te, y_te, _ = maker(10_000 + seed, n_test)
            for kind in ("minmax", "quantile"):
                Xs, Xt = fit_scale(X_tr, X_te, kind)
                for weighting, placement in METHODS:
                    p = Predictive(Xs, y_tr, Xt, weighting, placement).predict()
                    nll, brier, acc = scores(p, y_te)
                    rows.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "scale": kind,
                            "method": f"{weighting}+{placement}",
                            "nll": nll,
                            "brier": brier,
                            "accuracy": acc,
                        }
                    )
            if out is not None:
                pd.DataFrame(rows).to_csv(out, index=False)
            print(f"done: {dataset} seed {seed}", flush=True)
    return pd.DataFrame(rows)


def summary(df):
    """Mean over seeds, and the paired difference to split+mid with its SE."""
    base = df[df.method == "split+mid"].set_index(["dataset", "seed", "scale"])
    out = []
    for (dataset, kind, method), g in df.groupby(["dataset", "scale", "method"]):
        g = g.set_index(["dataset", "seed", "scale"])
        d = g.nll - base.nll.loc[g.index]
        out.append(
            {
                "dataset": dataset,
                "scale": kind,
                "method": method,
                "nll": g.nll.mean(),
                "brier": g.brier.mean(),
                "accuracy": g.accuracy.mean(),
                "nll_vs_split_mid": d.mean(),
                "se": d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
            }
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_train", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--out", default=str(HERE / "cube_predictive_check.csv"))
    args = parser.parse_args()
    df = run(args.n_seeds, args.n_train, args.n_test, out=args.out)
    pd.set_option("display.width", 200)
    print(summary(df).round(4).to_string(index=False))
    print(
        f"best possible NLL: {-(FLIP * np.log(FLIP) + (1 - FLIP) * np.log(1 - FLIP)):.4f}"
    )

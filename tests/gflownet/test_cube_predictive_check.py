"""Tests of scripts/tree/threshold_check/cube_predictive_check.py."""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln

CHECK_DIR = Path(__file__).resolve().parents[2] / "scripts" / "tree" / "threshold_check"
METHODS = [(w, p) for w in ("split", "gap", "chipman") for p in ("mid", "uniform")]


@pytest.fixture(scope="module")
def check():
    sys.path.insert(0, str(CHECK_DIR))
    import cube_predictive_check

    yield cube_predictive_check
    sys.path.remove(str(CHECK_DIR))


def small_data(seed=0, n=7, n_test=25):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 3, n), rng.uniform(0, 1, n)]).astype(float)
    y = rng.integers(0, 2, n)
    X_test = np.column_stack(
        [rng.uniform(-0.2, 1.2, n_test), rng.uniform(-0.2, 1.2, n_test)]
    )
    return X / np.maximum(X.max(0), 1e-9), y, X_test


def brute_force(X, y, X_test, weighting, placement, alpha=0.1):
    """Every tree of depth <= 2 listed explicitly, with its weight and prediction."""
    n_features = X.shape[1]
    log_prior = -(math.log(4) + math.log(n_features))
    log_b = 2 * gammaln(alpha) - gammaln(2 * alpha)

    def leaf(rows):
        n1 = y[rows].sum()
        c = np.array([len(rows) - n1, n1]) + alpha
        ll = gammaln(c).sum() - gammaln(c.sum()) - log_b
        return ll, np.full(len(X_test), (n1 + alpha) / (len(rows) + 2 * alpha))

    def trees(rows, depth):
        out = [leaf(rows)]
        if depth == 0:
            return out
        for f in range(n_features):
            w = np.unique(X[rows, f])
            for j in range(1, len(w)):
                a, b = w[j - 1], w[j]
                lw = {
                    "split": 0.0,
                    "gap": math.log((b - a) / (w[-1] - w[0])),
                    "chipman": -math.log(len(w) - 1),
                }[weighting]
                x = X_test[:, f]
                pl = (
                    (x <= (a + b) / 2).astype(float)
                    if placement == "mid"
                    else np.clip((b - x) / (b - a), 0, 1)
                )
                left = rows[X[rows, f] <= a]
                right = rows[X[rows, f] > a]
                for (ll_l, p_l), (ll_r, p_r) in itertools.product(
                    trees(left, depth - 1), trees(right, depth - 1)
                ):
                    out.append(
                        (log_prior + lw + ll_l + ll_r, pl * p_l + (1 - pl) * p_r)
                    )
        return out

    all_trees = trees(np.arange(len(y)), 2)[1:]  # the root is always split
    lw = np.array([t[0] for t in all_trees])
    w = np.exp(lw - lw.max())
    return (w / w.sum()) @ np.array([t[1] for t in all_trees])


@pytest.mark.parametrize("weighting, placement", METHODS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test__predictive__matches_brute_force(check, weighting, placement, seed):
    X, y, X_test = small_data(seed)
    ours = check.Predictive(X, y, X_test, weighting, placement).predict()
    theirs = brute_force(X, y, X_test, weighting, placement)
    assert np.allclose(ours, theirs, atol=1e-10)


@pytest.mark.parametrize("weighting", ["split", "gap", "chipman"])
def test__placement__same_prediction_on_training_points(check, weighting):
    X, y, _ = small_data(3)
    mid = check.Predictive(X, y, X, weighting, "mid").predict()
    uniform = check.Predictive(X, y, X, weighting, "uniform").predict()
    assert np.allclose(mid, uniform)


def test__weightings__agree_with_binary_features_only(check):
    rng = np.random.default_rng(4)
    X = rng.integers(0, 2, (20, 3)).astype(float)
    y = rng.integers(0, 2, 20)
    X_test = rng.integers(0, 2, (10, 3)).astype(float)
    preds = [check.Predictive(X, y, X_test, w, "mid").predict() for w, _ in METHODS]
    for p in preds[1:]:
        assert np.allclose(p, preds[0])


@pytest.mark.parametrize("weighting", ["gap", "chipman"])
def test__split_weights__sum_to_one_per_feature(check, weighting):
    X, y, X_test = small_data(5, n=12)
    pred = check.Predictive(X, y, X_test, weighting, "mid")
    totals = {}
    for f in range(X.shape[1]):
        vals = np.unique(X[:, f])
        n_gaps = len(vals) - 1
        totals[f] = n_gaps
    rows = np.arange(len(y))
    weights = [math.exp(lw) for _, _, lw, _ in pred.splits(rows)]
    start = 0
    for f in range(X.shape[1]):
        assert sum(weights[start : start + totals[f]]) == pytest.approx(1.0)
        start += totals[f]


def test__scores__perfect_and_uninformative(check):
    y = np.array([0, 1, 1, 0])
    nll, brier, acc = check.scores(np.array([0.5, 0.5, 0.5, 0.5]), y)
    assert nll == pytest.approx(math.log(2))
    assert brier == pytest.approx(0.25)
    nll, brier, acc = check.scores(y.astype(float), y)
    assert nll < 1e-9 and brier < 1e-20 and acc == 1

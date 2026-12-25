"""Tests of the exact-target check scripts in scripts/tree/threshold_check/."""

import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln

CHECK_DIR = Path(__file__).resolve().parents[2] / "scripts" / "tree" / "threshold_check"


@pytest.fixture(scope="module")
def scripts():
    sys.path.insert(0, str(CHECK_DIR))
    import cube_target_check
    import threshold_target_check

    yield threshold_target_check, cube_target_check
    sys.path.remove(str(CHECK_DIR))


def test__threshold_check__enumerator_matches_env(scripts, capsys):
    threshold_check, _ = scripts
    threshold_check.validate()
    out = capsys.readouterr().out
    assert out.count("MATCH") == 3
    assert "MISMATCH" not in out


def test__cube_check__measures_sum_to_one_and_grid_converges(scripts, capsys):
    _, cube_check = scripts
    cube_check.validate()
    out = capsys.readouterr().out
    error = float(re.search(r"max error ([0-9.e+-]+)", out).group(1))
    assert error < 1e-8
    tvs = [float(v) for v in re.findall(r"TV to the cube integral ([0-9.]+)", out)]
    assert len(tvs) == 3 and tvs[0] > tvs[1] > tvs[2]


def test__cube_check__same_log_z_as_reference(scripts, capsys):
    _, cube_check = scripts
    cube_check.validate()
    out = capsys.readouterr().out
    for n_ne, n_ref, z, z_ref in re.findall(
        r"non-empty trees (\d+) vs reference (\d+), log Z (-?[0-9.]+) vs (-?[0-9.]+)",
        out,
    ):
        assert n_ne == n_ref
        assert float(z) == pytest.approx(float(z_ref), abs=1e-5)


def test__threshold_check__control_has_no_ties_at_root(scripts):
    threshold_check, _ = scripts
    X_raw, y, _ = threshold_check.make_control(0, 100)
    X, cands, _ = threshold_check.mode_setup("grid_minmax", X_raw, 9)
    for j in range(X.shape[1]):
        splits = {tuple(X[:, j] <= t) for t in cands[j]}
        assert len(splits) == len(cands[j])


def small_data(seed, n=7):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 3, n), rng.uniform(0, 1, n)]).astype(float)
    return X, rng.integers(0, 2, n)


def brute_force_tvs(X, y, alpha=0.1):
    """
    Lists every masked tree of depth <= 2 with three weights per split: 1
    (each split once), its gap width relative to the node's range (masked
    cube), 1 / (number of splits of its feature at the node) (Chipman).
    """
    F = X.shape[1]
    log_prior = -(math.log(4) + math.log(F))
    log_b = 2 * gammaln(alpha) - gammaln(2 * alpha)

    def leaf(rows):
        n1 = y[rows].sum()
        c = np.array([len(rows) - n1, n1]) + alpha
        return gammaln(c).sum() - gammaln(c.sum()) - log_b

    def trees(rows, depth):
        out = [np.array([leaf(rows)] * 3)]
        if depth == 0:
            return out
        for f in range(F):
            w = np.unique(X[rows, f])
            for j in range(1, len(w)):
                lw = np.array(
                    [
                        0.0,
                        math.log((w[j] - w[j - 1]) / (w[-1] - w[0])),
                        -math.log(len(w) - 1),
                    ]
                )
                left = rows[X[rows, f] <= w[j - 1]]
                right = rows[X[rows, f] > w[j - 1]]
                for a, b in itertools.product(
                    trees(left, depth - 1), trees(right, depth - 1)
                ):
                    out.append(log_prior + lw + a + b)
        return out

    lw = np.array(trees(np.arange(len(y)), 2)[1:])  # the root is always split
    p = np.exp(lw - lw.max(0))
    p /= p.sum(0)
    split, gap, chipman = p.T
    return {
        "gap_vs_split": 0.5 * np.abs(gap - split).sum(),
        "gap_vs_chipman": 0.5 * np.abs(gap - chipman).sum(),
        "chipman_vs_split": 0.5 * np.abs(chipman - split).sum(),
    }


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test__tvs__match_brute_force(scripts, seed):
    """tv and tv_chipman of the reference and of the masked cube, against a
    brute-force listing of every tree."""
    threshold_check, cube_check = scripts
    X_raw, y = small_data(seed)
    expected = brute_force_tvs(X_raw, y)
    names = ["a", "b"]
    X = threshold_check.scale(X_raw, "minmax")
    row, _, _ = cube_check.CubeTarget(X, y, masked=True).metrics(names)
    assert row["tv"] == pytest.approx(expected["gap_vs_split"], abs=1e-10)
    assert row["tv_chipman"] == pytest.approx(expected["gap_vs_chipman"], abs=1e-10)
    Xr, cr, mr = threshold_check.reference_setup(X_raw)
    ref = threshold_check.Enumerator(Xr, y, cr, mr).all_trees()
    lw = threshold_check.chipman_log_weights(ref, Xr)
    chipman = dict(zip(lw, threshold_check.normalize(list(lw.values()))))
    tv = threshold_check.ref_row(ref, names, chipman)["tv_chipman"]
    assert tv == pytest.approx(expected["chipman_vs_split"], abs=1e-10)


def test__chipman_log_weights__equal_reference_with_binary_features(scripts):
    threshold_check, _ = scripts
    rng = np.random.default_rng(0)
    X_raw = rng.integers(0, 2, (15, 3)).astype(float)
    y = rng.integers(0, 2, 15)
    Xr, cr, mr = threshold_check.reference_setup(X_raw)
    ref = threshold_check.Enumerator(Xr, y, cr, mr).all_trees()
    lw = threshold_check.chipman_log_weights(ref, Xr)
    for k, v in ref.items():
        assert lw[k] == pytest.approx(v[1])

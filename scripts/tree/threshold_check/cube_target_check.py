"""
Cube (continuous threshold) rows for threshold_target_check.py.

With node_type="continuous", a threshold is a cube value u in [0, 1], mapped to
t = lower + u * (upper - lower), where [lower, upper] are the bounds from the
ancestors that split on the same feature (node.py, apply_threshold_rescale).
A perfectly trained GFlowNet has a density proportional to R over the u's, so
a functional tree tau gets the weight

    W(tau) = R(tau) * (measure, in u, of the thresholds that build tau).

For a child that splits on the root's feature, the bounds depend on the root's
t, so the measure is an integral over the root's gap, computed with
Gauss-Legendre quadrature (exact enough: the integrand is smooth on the gap).

Modes:
    cube_minmax, cube_quantile
        as in the env: any u, so splits that send every row to one side
        (empty leaves) are possible.
    cubemask_minmax, cubemask_quantile
        u mapped to the range [min, max) of the node's rows on the feature:
        no empty leaf, but each split still weighted by the width of its gap
        relative to that range.

Same metrics as threshold_target_check.py. Every non-empty functional tree has
a positive measure, so the cube misses nothing, and the TV on its own trees
equals the TV against the full reference.

Usage (from the gflownet-lib root, in its environment):
    PYTHONPATH=. python scripts/tree/threshold_check/cube_target_check.py --validate
    PYTHONPATH=. python scripts/tree/threshold_check/cube_target_check.py --n_seeds 10
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from threshold_target_check import (
    Enumerator,
    make_control,
    make_tied,
    reference_setup,
    scale,
)

GL_X, GL_W = np.polynomial.legendre.leggauss(16)
CUBE_MODES = ["cube_minmax", "cube_quantile", "cubemask_minmax", "cubemask_quantile"]


class CubeTarget:
    """
    Depth-2 cube trees, in blocks: one block per root split region, holding
    every combination of left-child and right-child options.

    rescale=False drops the division by (upper - lower): the threshold is then
    uniform on [0, 1] and only masked to the bounds. Used to check the
    integration against a fine grid, which has the same weighting.
    """

    def __init__(self, X, y, masked, rescale=True):
        self.X = X
        self.y = y
        self.masked = masked
        self.rescale = rescale
        self.n_features = X.shape[1]
        self.enum = Enumerator(X, y, None, True)
        self.prior = self.enum.log_prior_node

    def split_options(self, rows, g, lo, hi):
        """
        Splits of feature g at a node with these rows and bounds [lo, hi]
        (arrays over the quadrature points). Returns [(left_rows, measure)],
        each measure an array like lo.
        """
        rows = np.asarray(rows, dtype=int)
        vals = self.X[rows, g]
        w = np.unique(vals)
        ones = np.ones_like(lo)
        out = []
        if self.masked:
            if len(w) < 2:
                return out
            span = w[-1] - w[0]
            for j in range(1, len(w)):
                left = tuple(rows[vals <= w[j - 1]].tolist())
                out.append((left, ones * (w[j] - w[j - 1]) / span))
            return out
        span = (hi - lo) if self.rescale else ones
        if len(rows) == 0:
            return [((), (hi - lo) / span)]
        out.append(((), (w[0] - lo) / span))
        for j in range(1, len(w)):
            left = tuple(rows[vals <= w[j - 1]].tolist())
            out.append((left, ones * (w[j] - w[j - 1]) / span))
        out.append((tuple(rows.tolist()), (hi - w[-1]) / span))
        return out

    def child_options(self, rows, f_root, t, side):
        """Leaf, or one split, for a child of a root split on f_root at t."""
        rows_t = tuple(rows)
        keys = ["L"]
        log_r = [self.enum.leaf_loglik(rows_t)]
        empty = [len(rows_t) == 0]
        meas = [np.ones_like(t)]
        for g in range(self.n_features):
            if g == f_root:
                lo, hi = (
                    (np.zeros_like(t), t) if side == "left" else (t, np.ones_like(t))
                )
            else:
                lo, hi = np.zeros_like(t), np.ones_like(t)
            for left, m in self.split_options(rows_t, g, lo, hi):
                left_set = set(left)
                right = tuple(r for r in rows_t if r not in left_set)
                keys.append((g, left, "L", "L"))
                log_r.append(
                    self.prior
                    + self.enum.leaf_loglik(left)
                    + self.enum.leaf_loglik(right)
                )
                empty.append(len(left) == 0 or len(right) == 0)
                meas.append(m)
        return keys, np.array(log_r), np.array(empty), np.array(meas)

    def root_regions(self, f):
        """(left_rows, a, b, root_span) for each root split region on f."""
        rows = np.arange(len(self.y))
        vals = self.X[:, f]
        w = np.unique(vals)
        out = []
        if self.masked:
            if len(w) < 2:
                return out
            span = w[-1] - w[0]
            for j in range(1, len(w)):
                out.append(
                    (tuple(rows[vals <= w[j - 1]].tolist()), w[j - 1], w[j], span)
                )
            return out
        if w[0] > 0:
            out.append(((), 0.0, w[0], 1.0))
        for j in range(1, len(w)):
            out.append((tuple(rows[vals <= w[j - 1]].tolist()), w[j - 1], w[j], 1.0))
        if w[-1] < 1:
            out.append((tuple(rows.tolist()), w[-1], 1.0, 1.0))
        return out

    def blocks(self):
        """
        Yields (f, left, keys_L, keys_R, log_r, log_meas, empty) per root
        region, the last three as (n_L, n_R) matrices.
        """
        all_rows = tuple(range(len(self.y)))
        for f in range(self.n_features):
            for left, a, b, root_span in self.root_regions(f):
                right = tuple(r for r in all_rows if r not in set(left))
                t = a + (b - a) * (GL_X + 1) / 2
                q = (b - a) / 2 * GL_W / root_span
                kl, rl, el, ml = self.child_options(left, f, t, "left")
                kr, rr, er, mr = self.child_options(right, f, t, "right")
                meas = (ml * q) @ mr.T
                with np.errstate(divide="ignore"):
                    log_meas = np.log(np.clip(meas, 0, None))
                log_r = self.prior + rl[:, None] + rr[None, :]
                empty = el[:, None] | er[None, :]
                yield f, left, kl, kr, log_r, log_meas, empty

    def n_splits(self, rows, g):
        """Number of splits with both sides non-empty: distinct values - 1."""
        return len(np.unique(self.X[list(rows), g])) - 1 if len(rows) else 0

    def chipman_correction(self, keys, rows):
        """-log(number of splits of the feature) for each child option."""
        out = []
        for k in keys:
            if k == "L":
                out.append(0.0)
            else:
                n = self.n_splits(rows, k[0])
                out.append(-math.log(n) if n > 0 else -np.inf)
        return np.array(out)

    def tv_chipman(self, blocks):
        """
        TV between the cube target and the posterior under the Bayesian CART
        prior (every non-empty functional tree, with 1 / (number of splits of
        the chosen feature) at each node).
        """
        all_rows = tuple(range(len(self.y)))
        lw_c, lw_ch = [], []
        for f, left, kl, kr, lr, lm, e in blocks:
            right = tuple(r for r in all_rows if r not in set(left))
            root = self.n_splits(all_rows, f)
            corr = (
                -math.log(root)
                + self.chipman_correction(kl, left)[:, None]
                + self.chipman_correction(kr, right)[None, :]
            )
            valid = np.isfinite(lm) & (lm > -700)
            lw_c.append(np.where(valid, lr + lm, -np.inf))
            lw_ch.append(np.where(~e, lr + corr, -np.inf))
        z_c = logsumexp(np.concatenate([a.ravel() for a in lw_c]))
        z_ch = logsumexp(np.concatenate([a.ravel() for a in lw_ch]))
        return 0.5 * sum(
            np.abs(np.exp(a - z_c) - np.exp(b - z_ch)).sum()
            for a, b in zip(lw_c, lw_ch)
        )

    def metrics(self, feature_names):
        blocks = list(self.blocks())
        valid = [np.isfinite(lm) & (lm > -700) for _, _, _, _, _, lm, _ in blocks]
        log_zc = logsumexp(
            np.concatenate(
                [(lr + lm)[v] for (_, _, _, _, lr, lm, _), v in zip(blocks, valid)]
            )
        )
        nonempty = [v & ~e for (_, _, _, _, _, _, e), v in zip(blocks, valid)]
        log_zr = logsumexp(
            np.concatenate(
                [lr[ne] for (_, _, _, _, lr, _, _), ne in zip(blocks, nonempty)]
            )
        )
        n_nonempty = int(sum(ne.sum() for ne in nonempty))
        tv = mass_empty = 0.0
        root = np.zeros(self.n_features)
        for (f, _, _, _, lr, lm, e), v, ne in zip(blocks, valid, nonempty):
            p_c = np.where(v, np.exp(lr + lm - log_zc), 0.0)
            p_r = np.where(ne, np.exp(lr - log_zr), 0.0)
            tv += np.abs(p_c - p_r)[ne].sum()
            mass_empty += p_c[v & e].sum()
            root[f] += p_c.sum()
        tv = 0.5 * (tv + mass_empty)
        row = {
            "trees": np.inf,
            "functional": int(sum(v.sum() for v in valid)),
            "empty_trees": int(
                sum((v & e).sum() for (_, _, _, _, _, _, e), v in zip(blocks, valid))
            ),
            "mass_empty": mass_empty,
            "missing": 0.0,
            "tv": tv,
            "tv_within": tv,
            "tv_chipman": self.tv_chipman(blocks),
        }
        for f, name in enumerate(feature_names):
            row[f"root_{name}"] = root[f]
        return row, n_nonempty, log_zr

    def as_dict(self):
        """{key: weight}, for small data only."""
        out = {}
        for f, left, kl, kr, lr, lm, _ in self.blocks():
            for i, a in enumerate(kl):
                for j, b in enumerate(kr):
                    if np.isfinite(lm[i, j]):
                        out[(f, left, a, b)] = np.exp(lr[i, j] + lm[i, j])
        return out


def cube_setup(mode, X_raw):
    kind = "quantile" if mode.endswith("quantile") else "minmax"
    return scale(X_raw, kind), mode.startswith("cubemask")


def n_internal(key):
    if key == "L":
        return 0
    return 1 + n_internal(key[2]) + n_internal(key[3])


def validate(n_rows=12, seed=0):
    """
    1. In every block, the options of each child on each feature cover the
       whole cube: their measures sum to 1 at every quadrature point.
    2. Against a fine grid (no masking, no rescaling), whose copies, divided
       by (n + 1) per split, tend to the same weights: the TV should shrink
       as n grows.
    3. The non-empty trees of the cube are exactly the reference trees.
    """
    X_raw, y, names = make_tied(seed, n_rows)
    X = scale(X_raw, "minmax")

    cube = CubeTarget(X, y, masked=False, rescale=True)
    worst = 0.0
    for f in range(cube.n_features):
        for left, a, b, _ in cube.root_regions(f):
            t = a + (b - a) * (GL_X + 1) / 2
            for rows, side in (
                (left, "left"),
                (tuple(sorted(set(range(n_rows)) - set(left))), "right"),
            ):
                for g in range(cube.n_features):
                    if g == f:
                        lo, hi = (
                            (np.zeros_like(t), t)
                            if side == "left"
                            else (t, np.ones_like(t))
                        )
                    else:
                        lo, hi = np.zeros_like(t), np.ones_like(t)
                    total = sum(m for _, m in cube.split_options(rows, g, lo, hi))
                    worst = max(worst, float(np.abs(total - 1).max()))
    print(f"1. measures sum to 1: max error {worst:.2e}")

    exact = CubeTarget(X, y, masked=False, rescale=False).as_dict()
    z = sum(exact.values())
    for n in (20, 40, 80):
        step = 1.0 / (n + 1)
        grid = [0.0 + step * np.arange(1, n + 1)] * X.shape[1]
        trees = Enumerator(X, y, grid, False).all_trees()
        w = {
            k: v[0] * np.exp(v[1]) / (n + 1) ** n_internal(k) for k, v in trees.items()
        }
        zg = sum(w.values())
        tv = 0.5 * sum(
            abs(w.get(k, 0) / zg - exact.get(k, 0) / z) for k in set(w) | set(exact)
        )
        print(f"2. fine grid n={n}: TV to the cube integral {tv:.4f}")

    Xr, cr, mr = reference_setup(X_raw)
    ref = Enumerator(Xr, y, cr, mr).all_trees()
    for masked in (False, True):
        _, n_ne, log_zr = CubeTarget(X, y, masked=masked).metrics(names)
        ref_z = logsumexp([v[1] for v in ref.values()])
        print(
            f"3. masked={masked}: non-empty trees {n_ne} vs reference {len(ref)}, "
            f"log Z {log_zr:.6f} vs {ref_z:.6f}"
        )


def run(n_seeds, n_rows, check_ref):
    rows = []
    for dataset, maker in (("tied", make_tied), ("control", make_control)):
        for seed in range(n_seeds):
            X_raw, y, names = maker(seed, n_rows)
            generic = [f"f{j}" for j in range(len(names))]
            ref = None
            if check_ref(dataset, seed):
                Xr, cr, mr = reference_setup(X_raw)
                ref = Enumerator(Xr, y, cr, mr).all_trees()
                ref_z = logsumexp([v[1] for v in ref.values()])
            for mode in CUBE_MODES:
                X, masked = cube_setup(mode, X_raw)
                row, n_ne, log_zr = CubeTarget(X, y, masked).metrics(generic)
                if ref is not None:
                    assert n_ne == len(ref), (mode, n_ne, len(ref))
                    assert abs(log_zr - ref_z) < 1e-6, (mode, log_zr, ref_z)
                rows.append({"dataset": dataset, "seed": seed, "mode": mode, **row})
            print(f"done: {dataset} seed {seed}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_rows", type=int, default=100)
    parser.add_argument(
        "--out", default=str(Path(__file__).resolve().parent / "cube_target_check.csv")
    )
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        # The reference check is cheap on tied, slow on control: seed 0 only
        df = run(args.n_seeds, args.n_rows, lambda d, s: d == "tied" or s == 0)
        df.to_csv(args.out, index=False)
        cols = [
            "functional",
            "empty_trees",
            "mass_empty",
            "missing",
            "tv",
            "tv_chipman",
        ]
        root_cols = [c for c in df.columns if c.startswith("root_")]
        pd.set_option("display.width", 200)
        print(
            df.groupby(["dataset", "mode"], sort=False)[cols + root_cols]
            .mean()
            .round(3)
        )
        print(
            df.groupby(["dataset", "mode"], sort=False)["tv"]
            .agg(["min", "max"])
            .round(3)
        )

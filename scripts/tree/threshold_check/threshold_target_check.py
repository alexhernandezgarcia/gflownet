"""
Exact check of the distribution each threshold mode asks the GFlowNet to learn.
No training: every depth-2 tree is enumerated and its reward is computed.

A perfectly trained GFlowNet samples each terminal state with probability
R(x) / Z. Several terminal states can route the training data in exactly the
same way (same structure, same feature at each node, same rows sent left at
each node): they are copies of one "functional tree" and have the same reward.
So the GFlowNet samples a functional tree tau with probability

    p_mode(tau) = m(tau) R(tau) / sum_tau' m(tau') R(tau'),

where m(tau) is its number of copies in the mode (every mode here has a
finite list of thresholds; the continuous cube, where m(tau) is a gap width,
is in cube_target_check.py). The reference is the
Bayesian posterior over functional trees whose splits all send rows to both
sides, each counted once:

    p_ref(tau) = R(tau) / sum_tau' R(tau').

It is built with every midpoint of every feature and the per-node masking.
This reference counts each split once, which favours features with more
distinct values; tv_chipman compares instead with the Bayesian CART
posterior, which gives each feature the same total weight (see tv_chipman
below). Both are reported.

Modes:
    grid_minmax        grid on min-max scaled data, no masking (the grid
                       of DT-GFN's code, which only masks the thresholds
                       excluded by the ancestors' splits)
    grid_quantile      the same grid on quantile-transformed data, no masking
    gridmask_minmax    the same grid, with the per-node masking of `data`
    gridmask_quantile  the same quantile grid, with the per-node masking
    data               threshold_mode="data" (midpoints capped at n_thresholds,
                       chosen at quantiles, with the per-node masking)

Reported per mode:
    trees          number of terminal states
    functional     number of distinct functional trees among them
    empty_trees    terminal states with an empty leaf
    mass_empty     target probability of the trees with an empty leaf
    missing        reference probability of the trees the mode cannot build
    tv             total variation between p_mode and p_ref
    tv_within      total variation between p_mode and p_ref restricted to the
                   trees the mode can build without an empty leaf (duplicates
                   only, without the missing trees)
    tv_chipman     total variation between p_mode and the posterior under the
                   Bayesian CART prior (p_ref with 1 / (number of splits of
                   the chosen feature) at each node)
    root_<f>       target probability that the root splits on feature f

Reward as in gflownet.proxy.tree.CategoricalTreeProxy with the settings of
mixed_classification_tree: Dirichlet-multinomial likelihood (alpha = 0.1 per
class; an empty leaf adds 0), node_count prior -(log 4 + log F) per internal
node, reward = exp(log posterior). Grid semantics as in mixed_node.py and
tree.py: thresholds k / (n + 1), k = 1..n; a threshold t on feature f is
allowed if lower_f <= t <= upper_f, the bounds coming from the ancestors that
split on f (inclusive, so a child can repeat its parent's threshold).

Usage (from the gflownet-lib root, in its environment):
    PYTHONPATH=. python scripts/tree/threshold_check/threshold_target_check.py --validate
    PYTHONPATH=. python scripts/tree/threshold_check/threshold_target_check.py --n_seeds 10 --n_thresholds 9

The tied and control datasets come from
scripts/tree/dataset_generators/make_tied_control.py.
"""

import argparse
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

from gflownet.envs.tree.tree import Tree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dataset_generators"))
from make_tied_control import make_control, make_tied  # noqa: E402

ALPHA = 0.1
MAX_DEPTH = 2
MODES = ["grid_minmax", "grid_quantile", "gridmask_minmax", "gridmask_quantile", "data"]


def scale(X, kind):
    """Min-max scaling, as Tree does; with kind="quantile", a quantile transform
    first, as prepare_mixed_datasets.py does for the *_quantile datasets."""
    X = np.asarray(X, dtype=float)
    if kind == "quantile":
        qt = QuantileTransformer(n_quantiles=min(1000, len(X)), random_state=0)
        X = qt.fit_transform(X)
    return MinMaxScaler().fit_transform(X)


def env_input(X_raw, kind):
    """What Tree receives in a real run: the raw data, or the quantile data
    written by prepare_mixed_datasets.py. Tree then min-max scales it once."""
    X = np.asarray(X_raw, dtype=float)
    if kind == "quantile":
        qt = QuantileTransformer(n_quantiles=min(1000, len(X)), random_state=0)
        X = qt.fit_transform(X)
    return X


def mode_setup(mode, X_raw, n_thresholds):
    """Scaled data, candidate thresholds per feature, and masking flag."""
    if mode == "data":
        X = scale(X_raw, "minmax")
        cands = [
            Tree._data_thresholds(X[:, j], n_thresholds) for j in range(X.shape[1])
        ]
        return X, cands, True
    kind = "quantile" if mode.endswith("quantile") else "minmax"
    X = scale(X_raw, kind)
    # Computed as in mixed_node.py, so that a value lying exactly on a grid
    # threshold is routed as in the env (3/5 != 0.2 * 3 in floating point)
    step = 1.0 / (n_thresholds + 1)
    grid = 0.0 + step * np.arange(1, n_thresholds + 1)
    return X, [grid] * X.shape[1], mode.startswith("gridmask")


def reference_setup(X_raw):
    """Every midpoint of every feature, with masking: each functional tree once."""
    X = scale(X_raw, "minmax")
    cands = [Tree._data_thresholds(X[:, j], len(X)) for j in range(X.shape[1])]
    return X, cands, True


class Enumerator:
    """
    Enumerates the trees of depth <= MAX_DEPTH, aggregated by functional tree.

    A functional tree is a nested key: "L" for a leaf, or
    (feature, rows sent left, left key, right key) for a split. Two terminal
    states with the same key route the training data identically, so they have
    the same likelihood and the same number of internal nodes.

    subtrees() returns {key: [count, log_reward, has_empty_leaf]}.
    """

    def __init__(self, X, y, cands, masked):
        self.X = X
        self.y = y
        self.cands = cands
        self.masked = masked
        self.n_features = X.shape[1]
        self.log_prior_node = -(math.log(4) + math.log(self.n_features))
        a = np.full(2, ALPHA)
        self.log_b_alpha = gammaln(a).sum() - gammaln(a.sum())
        self.cache = {}

    def leaf_loglik(self, rows):
        if len(rows) == 0:
            return 0.0
        counts = np.bincount(self.y[list(rows)], minlength=2) + ALPHA
        return gammaln(counts).sum() - gammaln(counts.sum()) - self.log_b_alpha

    def subtrees(self, rows, bounds, depth, allow_leaf=True):
        cache_key = (rows, bounds, depth, allow_leaf)
        if cache_key in self.cache:
            return self.cache[cache_key]
        out = {}
        if allow_leaf:
            out["L"] = [1, self.leaf_loglik(rows), len(rows) == 0]
        if depth > 0:
            rows_arr = np.array(rows, dtype=int)
            for f in range(self.n_features):
                lo, hi = bounds[f]
                seen_left = set()
                values = self.X[rows_arr, f] if len(rows) else np.array([])
                for t in self.cands[f]:
                    if t < lo or t > hi:
                        continue
                    go_left = values <= t
                    left = tuple(rows_arr[go_left].tolist())
                    right = tuple(rows_arr[~go_left].tolist())
                    if self.masked:
                        # Non-empty on both sides, one threshold per split
                        if not left or not right or left in seen_left:
                            continue
                        seen_left.add(left)
                    b_left = bounds[:f] + ((lo, float(t)),) + bounds[f + 1 :]
                    b_right = bounds[:f] + ((float(t), hi),) + bounds[f + 1 :]
                    sub_l = self.subtrees(left, b_left, depth - 1)
                    sub_r = self.subtrees(right, b_right, depth - 1)
                    for kl, (cl, rl, el) in sub_l.items():
                        for kr, (cr, rr, er) in sub_r.items():
                            key = (f, left, kl, kr)
                            if key in out:
                                out[key][0] += cl * cr
                            else:
                                out[key] = [
                                    cl * cr,
                                    self.log_prior_node + rl + rr,
                                    el or er,
                                ]
        self.cache[cache_key] = out
        return out

    def all_trees(self):
        rows = tuple(range(len(self.y)))
        bounds = ((0.0, 1.0),) * self.n_features
        return self.subtrees(rows, bounds, MAX_DEPTH, allow_leaf=False)


def normalize(log_weights):
    lw = np.array(log_weights)
    m = lw.max()
    return np.exp(lw - m) / np.exp(lw - m).sum()


def within(trees):
    """
    Bias of the mode's target on its own trees, without the resolution limit:
    TV between p_mode and the posterior restricted to the functional trees
    the mode can build without an empty leaf, each counted once. It is 0 for
    a mode with one copy per tree and no empty leaf, whatever its thresholds.
    """
    keys = list(trees)
    p_mode = normalize([math.log(trees[k][0]) + trees[k][1] for k in keys])
    valid = [k for k in keys if not trees[k][2]]
    p_cond = dict(zip(valid, normalize([trees[k][1] for k in valid])))
    tv = 0.5 * sum(abs(p - p_cond.get(k, 0.0)) for k, p in zip(keys, p_mode))
    return {"tv_within": tv}


def chipman_log_weights(ref, X):
    """
    Log weights of the reference trees under the Bayesian CART prior of
    Chipman, George and McCulloch (1998): at each internal node, the split
    also gets 1 / (number of splits of its feature at that node), the number
    of distinct values of the node's rows on that feature minus one.
    """

    def correction(key, rows):
        if key == "L":
            return 0.0
        f, left, kl, kr = key
        n_splits = len(np.unique(X[list(rows), f])) - 1
        left_set = set(left)
        right = tuple(r for r in rows if r not in left_set)
        return -math.log(n_splits) + correction(kl, left) + correction(kr, right)

    rows = tuple(range(len(X)))
    return {k: v[1] + correction(k, rows) for k, v in ref.items()}


def compare(trees, ref, feature_names, chipman=None):
    keys = list(trees)
    p_mode = dict(
        zip(keys, normalize([math.log(trees[k][0]) + trees[k][1] for k in keys]))
    )
    ref_keys = list(ref)
    p_ref = dict(zip(ref_keys, normalize([ref[k][1] for k in ref_keys])))
    for k in keys:
        if k in ref:
            assert abs(trees[k][1] - ref[k][1]) < 1e-8, "same routing, different reward"
    union = set(keys) | set(ref_keys)
    row = {
        **within(trees),
        "trees": sum(v[0] for v in trees.values()),
        "functional": len(keys),
        "empty_trees": sum(v[0] for v in trees.values() if v[2]),
        "mass_empty": sum(p_mode[k] for k in keys if trees[k][2]),
        "missing": sum(p_ref[k] for k in ref_keys if k not in trees),
        "tv": 0.5 * sum(abs(p_mode.get(k, 0.0) - p_ref.get(k, 0.0)) for k in union),
    }
    if chipman is not None:
        row["tv_chipman"] = tv_to(p_mode, chipman)
    for f, name in enumerate(feature_names):
        row[f"root_{name}"] = sum(p for k, p in p_mode.items() if k[0] == f)
    return row


def tv_to(p, q):
    """TV between two distributions given as {key: probability}."""
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def ref_row(ref, feature_names, chipman=None):
    p_ref = dict(zip(ref, normalize([v[1] for v in ref.values()])))
    row = {
        "trees": len(ref),
        "functional": len(ref),
        "empty_trees": 0,
        "mass_empty": 0.0,
        "missing": 0.0,
        "tv": 0.0,
    }
    if chipman is not None:
        row["tv_chipman"] = tv_to(p_ref, chipman)
    for f, name in enumerate(feature_names):
        row[f"root_{name}"] = sum(p for k, p in p_ref.items() if k[0] == f)
    return row


def run(n_seeds, n_thresholds, n_rows):
    rows = []
    for dataset, maker in (("tied", make_tied), ("control", make_control)):
        for seed in range(n_seeds):
            X_raw, y, names = maker(seed, n_rows)
            Xr, cr, mr = reference_setup(X_raw)
            ref = Enumerator(Xr, y, cr, mr).all_trees()
            lw_chipman = chipman_log_weights(ref, Xr)
            chipman = dict(zip(lw_chipman, normalize(list(lw_chipman.values()))))
            # Root marginals use generic names so the two datasets share columns
            generic = [f"f{j}" for j in range(len(names))]
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "mode": "reference",
                    **ref_row(ref, generic, chipman),
                }
            )
            for mode in MODES:
                X, cands, masked = mode_setup(mode, X_raw, n_thresholds)
                trees = Enumerator(X, y, cands, masked).all_trees()
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "mode": mode,
                        **compare(trees, ref, generic, chipman),
                    }
                )
            print(f"done: {dataset} seed {seed}", flush=True)
    return pd.DataFrame(rows)


def env_keys(env, state):
    """Functional key of a terminal env state, built like Enumerator's keys."""
    X = env.X_train

    def key(k, rows):
        if k >= env.max_nodes or not env._node_is_done(k, state):
            return "L"
        f = env.node_env.get_feature(state[k]) - 1
        t = env.get_split_value(k, state)
        rows_arr = np.array(rows, dtype=int)
        go_left = X[rows_arr, f] <= t if len(rows) else np.array([], dtype=bool)
        left = tuple(rows_arr[go_left].tolist())
        right = tuple(rows_arr[~go_left].tolist())
        return (
            f,
            left,
            key(Tree.left_child_idx(k), left),
            key(Tree.right_child_idx(k), right),
        )

    return key(0, tuple(range(len(X))))


def env_terminal_counts(env):
    """{functional key: number of distinct terminal states}, by DFS over the env."""
    env.reset()
    states = {}

    def dfs(state, done):
        if done:
            states[env.state2readable(state)] = deepcopy(state)
            return
        env.set_state(deepcopy(state), done=False)
        for action in env.get_valid_actions():
            env.set_state(deepcopy(state), done=False)
            next_state, _, valid = env.step(action)
            assert valid
            dfs(deepcopy(next_state), env.done)

    dfs(deepcopy(env.source), False)
    counts = {}
    for state in states.values():
        k = env_keys(env, state)
        counts[k] = counts.get(k, 0) + 1
    return counts


def validate(n_thresholds=4, n_rows=30, seed=0):
    """
    Checks the enumerator against a DFS over the real Tree env, on a small tied
    dataset: same functional trees, same number of copies of each. Only the
    modes the env has (grid and data); gridmask has no env counterpart.
    """
    X_raw, y, names = make_tied(seed, n_rows)
    for mode, env_mode in (
        ("grid_minmax", "grid"),
        ("grid_quantile", "grid"),
        ("data", "data"),
    ):
        X, cands, masked = mode_setup(mode, X_raw, n_thresholds)
        mine = {k: v[0] for k, v in Enumerator(X, y, cands, masked).all_trees().items()}
        kind = "quantile" if mode.endswith("quantile") else "minmax"
        env = Tree(
            max_depth=MAX_DEPTH,
            node_type="mixed",
            X_train=env_input(X_raw, kind),
            y_train=y,
            threshold_mode=env_mode,
            node_kwargs={
                "features": names,
                "categorical_features": [],
                "n_thresholds": n_thresholds,
            },
        )
        theirs = env_terminal_counts(env)
        same = mine == theirs
        print(
            f"{mode}: enumerator {sum(mine.values())} trees / {len(mine)} functional, "
            f"env {sum(theirs.values())} trees / {len(theirs)} functional -> "
            f"{'MATCH' if same else 'MISMATCH'}"
        )
        if not same:
            only_mine = set(mine) - set(theirs)
            only_env = set(theirs) - set(mine)
            diff = [k for k in set(mine) & set(theirs) if mine[k] != theirs[k]]
            print(
                f"  only enumerator: {len(only_mine)}, only env: {len(only_env)}, "
                f"different counts: {len(diff)}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_thresholds", type=int, default=9)
    parser.add_argument("--n_rows", type=int, default=100)
    parser.add_argument("--out", default=str(HERE / "threshold_target_check.csv"))
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        df = run(args.n_seeds, args.n_thresholds, args.n_rows)
        df.to_csv(args.out, index=False)
        cols = [
            "trees",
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

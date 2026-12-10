"""
Tests for the Tree environment with mixed nodes (``node_type="mixed"``):
numeric features split with ``x <= t`` (discrete thresholds) and categorical
features with ``x in L`` in the same tree.

- ``Tree(node_type="mixed", node_kwargs={"features": [...],
  "categorical_features": [...], "n_categories": [...], "n_thresholds": n})``.
  When the tree is built from data, ``n_categories`` is derived from the
  categorical columns, and only the numeric columns are min-max scaled.
- Node actions ``(0, stage, option)``: stage 0 = feature, 1 = threshold,
  2 = subset (with these sizes, the three stages have different action spaces,
  so the stage is also the unique index).
- Constraints: a categorical ancestor ``x[f] in L`` restricts the available
  categories of ``f`` below it; a numeric ancestor ``x[f] <= t`` bounds the
  thresholds of ``f`` below it. Features of the other type are not affected.
"""

from copy import deepcopy
from itertools import combinations

import common
import numpy as np
import pandas as pd
import pytest

from gflownet.envs.tree.tree import Tree
from gflownet.proxy.tree import _route_samples_to_leaves

FEATURES = ["color", "age", "shape"]
CATEGORICAL = ["color", "shape"]
N_CATEGORIES = [3, None, 2]
N_THRESHOLDS = 4

COLOR, AGE, SHAPE = 1, 2, 3  # 1-based feature Choice indices


def _make_tree(max_depth, **kwargs):
    return Tree(
        max_depth=max_depth,
        node_type="mixed",
        node_kwargs={
            "features": FEATURES,
            "categorical_features": CATEGORICAL,
            "n_categories": N_CATEGORIES,
            "n_thresholds": N_THRESHOLDS,
        },
        **kwargs,
    )


@pytest.fixture
def env_mixed_depth1():
    return _make_tree(1)


@pytest.fixture
def env_mixed_depth2():
    return _make_tree(2)


@pytest.fixture
def mixed_csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "color": rng.integers(0, 3, n),
            "age": rng.uniform(20, 80, n),
            "shape": rng.integers(0, 2, n),
        }
    )
    df.loc[:2, "color"] = [0, 1, 2]
    df.loc[:1, "shape"] = [0, 1]
    df["class"] = ((df["color"] == 1) & (df["age"] < 50)).astype(int)
    df["Split"] = ["train"] * 30 + ["test"] * 10
    path = tmp_path / "mixed.csv"
    df.to_csv(path, index=False)
    return path


# Helpers


def _toggle(tree, node_idx):
    _, _, valid = tree.step(tree._pad_action((node_idx,), -1))
    assert valid


def _step(tree, stage, option):
    _, _, valid = tree.step((0, stage, option))
    return valid


def _build_numeric(tree, node_idx, feature_idx, threshold_option):
    _toggle(tree, node_idx)
    for stage, option in [(0, feature_idx), (0, -1), (1, threshold_option), (1, -1)]:
        assert _step(tree, stage, option), (node_idx, stage, option)
    _toggle(tree, node_idx)


def _build_categorical(tree, node_idx, feature_idx, codes):
    _toggle(tree, node_idx)
    assert _step(tree, 0, feature_idx) and _step(tree, 0, -1)
    for c in sorted(codes):
        assert _step(tree, 2, c + 1), (node_idx, c)
    assert _step(tree, 2, -1)
    _toggle(tree, node_idx)


def _start(tree, node_idx, feature_idx):
    _toggle(tree, node_idx)
    assert _step(tree, 0, feature_idx) and _step(tree, 0, -1)


def _valid_options(tree, stage):
    return {
        a[2] for a in tree.get_valid_actions() if a[:2] == (0, stage) and a[2] != -1
    }


# Counting trees


def _subset_splits(available):
    a = sorted(available)
    if len(a) < 2:
        return []
    first, rest = a[0], a[1:]
    return [
        {first, *combo} for r in range(len(rest)) for combo in combinations(rest, r)
    ]


def count_trees(max_depth):
    """
    Independent count (no env code) of the distinct mixed trees with a split at
    the root. Categorical features: subsets of the available categories (left
    A & L, right A - L). Numeric features: thresholds 1..N_THRESHOLDS within the
    inherited bounds [lo, hi] (left [lo, t], right [t, hi], inclusive as in
    Tree._get_threshold_bounds).
    """

    def T(avail, bounds, d):
        if d == 0:
            return 1
        total = 1
        for j in range(len(FEATURES)):
            if FEATURES[j] in CATEGORICAL:
                for left in _subset_splits(avail[j]):
                    al, ar = list(avail), list(avail)
                    al[j], ar[j] = avail[j] & left, avail[j] - left
                    total += T(al, bounds, d - 1) * T(ar, bounds, d - 1)
            else:
                lo, hi = bounds[j]
                for t in range(lo, hi + 1):
                    bl, br = list(bounds), list(bounds)
                    bl[j], br[j] = (lo, t), (t, hi)
                    total += T(avail, bl, d - 1) * T(avail, br, d - 1)
        return total

    avail = [set(range(k)) if k else set() for k in N_CATEGORIES]
    bounds = [(1, N_THRESHOLDS)] * len(FEATURES)
    return T(avail, bounds, max_depth) - 1


def count_env_trees(env):
    """Distinct terminal trees reached by a DFS over all valid forward actions."""
    env.reset()
    trees = set()

    def dfs(state, done):
        if done:
            trees.add(env.state2readable(state))
            return
        env.set_state(deepcopy(state), done=False)
        for action in env.get_valid_actions():
            env.set_state(deepcopy(state), done=False)
            next_state, _, valid = env.step(action)
            assert valid
            dfs(deepcopy(next_state), env.done)

    dfs(deepcopy(env.source), False)
    return len(trees)


def test__count_trees__depth1_by_hand():
    # color: 2^(3-1) - 1 = 3 subsets, age: 4 thresholds, shape: 1 subset
    assert count_trees(1) == 3 + 4 + 1


@pytest.mark.parametrize("max_depth", [1, 2])
def test__env_reaches_exactly_the_counted_trees(max_depth):
    assert count_env_trees(_make_tree(max_depth)) == count_trees(max_depth)


def _make_wide_tree(n_features, n_thresholds, max_depth=2):
    """Half categorical features (3 categories), half numeric."""
    features = [f"f{i}" for i in range(n_features)]
    n_cat = n_features // 2
    return Tree(
        max_depth=max_depth,
        node_type="mixed",
        node_kwargs={
            "features": features,
            "categorical_features": features[:n_cat],
            "n_categories": [3] * n_cat + [None] * (n_features - n_cat),
            "n_thresholds": n_thresholds,
        },
    )


@pytest.mark.parametrize(
    "make_env",
    [
        lambda: _make_tree(2),
        # 9 features and 9 thresholds: the feature and threshold Choices share
        # a unique env
        lambda: _make_wide_tree(9, 9),
    ],
    ids=["default", "shared_unique_env"],
)
def test__done_tree_restored_on_fresh_env_steps_back_to_source(make_env):
    # Random forward trajectory to a done tree, then set_state(done=True) on a
    # fresh env (as with replay buffers) and random valid backward actions:
    # there must always be one, each must be valid, and they must reach the
    # source.
    rng = np.random.default_rng(0)
    for _ in range(50):
        env = make_env()
        env.reset()
        while not env.done:
            actions = env.get_valid_actions()
            _, _, valid = env.step(actions[rng.integers(len(actions))])
            assert valid
        fresh = make_env()
        fresh.reset()
        fresh.set_state(deepcopy(env.state), done=True)
        for _ in range(500):
            if fresh.is_source():
                break
            actions = fresh.get_valid_actions(backward=True)
            assert actions, fresh.state
            _, _, valid = fresh.step_backwards(actions[rng.integers(len(actions))])
            assert valid
        assert fresh.is_source()


# Building and constraints


def test__numeric_and_categorical_nodes_in_one_tree(env_mixed_depth2):
    env = env_mixed_depth2
    env.reset()
    _build_categorical(env, 0, COLOR, {0})  # root: color in {red}
    _build_numeric(env, 1, AGE, 2)  # left child: age <= t_2
    node = env.node_env
    assert node.get_feature(env.state[0]) == COLOR
    assert node.get_threshold(env.state[0]) == 0b001
    assert node.get_feature(env.state[1]) == AGE
    assert np.isclose(node.get_threshold(env.state[1]), node.threshold_values[1])
    assert env.state[1]["_active"] == 1 and env.state[0]["_active"] == 2
    assert env.step(env.eos)[2]
    assert env.done


def test__categorical_ancestor_restricts_categories_not_thresholds(env_mixed_depth2):
    env = env_mixed_depth2
    env.reset()
    _build_categorical(env, 0, COLOR, {0})  # left: color = red only
    _start(env, 1, AGE)
    assert _valid_options(env, 1) == {1, 2, 3, 4}  # thresholds not affected
    env.reset()
    _build_categorical(env, 0, COLOR, {0})
    _toggle(env, 1)
    # left of color in {red}: color has 1 category left, cannot be chosen
    assert _valid_options(env, 0) == {AGE, SHAPE}
    env.reset()
    _build_categorical(env, 0, COLOR, {0})
    _start(env, 2, COLOR)  # right: color in {green, blue}
    assert _valid_options(env, 2) == {2}  # forced min(A) = 1 -> option 2


def test__numeric_ancestor_bounds_thresholds_not_categories(env_mixed_depth2):
    env = env_mixed_depth2
    env.reset()
    _build_numeric(env, 0, AGE, 2)  # root: age <= t_2
    _start(env, 1, AGE)  # left: thresholds <= t_2
    assert _valid_options(env, 1) == {1, 2}
    env.reset()
    _build_numeric(env, 0, AGE, 2)
    _start(env, 2, AGE)  # right: thresholds >= t_2
    assert _valid_options(env, 1) == {2, 3, 4}
    env.reset()
    _build_numeric(env, 0, AGE, 2)
    _start(env, 1, COLOR)  # categories not affected
    assert _valid_options(env, 2) == {1}  # forced min(A) = 0


def test__threshold_bounds_ignore_categorical_ancestor_on_other_feature(
    env_mixed_depth2,
):
    env = env_mixed_depth2
    env.reset()
    _build_categorical(env, 0, SHAPE, {0})
    _start(env, 2, AGE)
    assert env._get_threshold_bounds(2, env.state) == (0.0, 1.0)


# Data


def test__data__scales_only_numeric_columns(mixed_csv):
    env = Tree(
        max_depth=2,
        node_type="mixed",
        data_path=str(mixed_csv),
        node_kwargs={"categorical_features": CATEGORICAL, "n_thresholds": 4},
    )
    raw = pd.read_csv(mixed_csv)
    train = raw[raw["Split"] == "train"]
    assert list(env.node_env.features) == FEATURES
    assert env.node_env.n_categories == [3, 0, 2]
    assert np.array_equal(env.X_train[:, 0], train["color"].values)
    assert np.array_equal(env.X_train[:, 2], train["shape"].values)
    assert env.X_train[:, 1].min() == 0.0 and env.X_train[:, 1].max() == 1.0


def test__data__categorical_features_by_index(mixed_csv):
    env = Tree(
        max_depth=1,
        node_type="mixed",
        data_path=str(mixed_csv),
        node_kwargs={"categorical_features": [0, 2], "n_thresholds": 4},
    )
    assert env.node_env.categorical_indices == [0, 2]


def test__routing__env_and_proxy_agree(mixed_csv):
    env = Tree(
        max_depth=2,
        node_type="mixed",
        data_path=str(mixed_csv),
        node_kwargs={"categorical_features": CATEGORICAL, "n_thresholds": 4},
    )
    env.reset()
    _build_categorical(env, 0, COLOR, {0})  # root: color in {0}
    _build_numeric(env, 1, AGE, 2)  # left: age <= t_2
    X = env.X_train
    t = env.node_env.threshold_values[1]
    expected = {
        3: np.where((X[:, 0] == 0) & (X[:, 1] <= t))[0].tolist(),
        4: np.where((X[:, 0] == 0) & (X[:, 1] > t))[0].tolist(),
        2: np.where(X[:, 0] != 0)[0].tolist(),
    }
    env_leaves = env._route_samples(env.state, X)
    proxy_leaves = _route_samples_to_leaves(env, env.state, X)
    for leaves in (env_leaves, proxy_leaves):
        assert {k: sorted(v) for k, v in leaves.items() if v} == {
            k: v for k, v in expected.items() if v
        }


# Generic test suite


_REPEATS = {
    "test__reset__state_is_source": 10,
    "test__trajectories_are_reversible": 10,
    "test__step_random__does_not_sample_invalid_actions_forward": 10,
    "test__step_random__does_not_sample_invalid_actions_backward": 10,
    "test__get_mask__is_consistent_regardless_of_inputs": 10,
    "test__get_valid_actions__is_consistent_regardless_of_inputs": 10,
    "test__sample_backwards_reaches_source": 10,
    "test__state2readable__is_reversible": 20,
    "test__gflownet_minimal_runs": 3,
}
_N_STATES = {
    "test__backward_actions_have_nonzero_forward_prob": 3,
    "test__sample_backwards_reaches_source": 3,
    "test__get_logprobs__all_finite_in_random_forward_transitions": 10,
    "test__get_logprobs__all_finite_in_random_backward_transitions": 10,
}
_BATCH_SIZE = {
    "test__sample_actions__get_logprobs__batched_forward_trajectories": 10,
    "test__sample_actions__get_logprobs__batched_backward_trajectories": 10,
    "test__get_logprobs__all_finite_in_accumulated_forward_trajectories": 10,
    "test__gflownet_minimal_runs": 10,
}


class TestTreeMixedDepth1(common.BaseTestsContinuous):
    @pytest.fixture(autouse=True)
    def setup(self, env_mixed_depth1):
        self.env = env_mixed_depth1
        self.repeats = _REPEATS
        self.n_states = _N_STATES
        self.batch_size = _BATCH_SIZE


class TestTreeMixedDepth2(common.BaseTestsContinuous):
    @pytest.fixture(autouse=True)
    def setup(self, env_mixed_depth2):
        self.env = env_mixed_depth2
        self.repeats = _REPEATS
        self.n_states = _N_STATES
        self.batch_size = _BATCH_SIZE

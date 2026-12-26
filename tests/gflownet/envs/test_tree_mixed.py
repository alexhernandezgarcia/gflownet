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


# Data-driven thresholds (threshold_mode="data" and "node")


@pytest.fixture
def discrete_csv(tmp_path):
    """color: categorical (3); pclass: integers 1-3; age: continuous; const: one value."""
    rng = np.random.default_rng(0)
    n = 50
    df = pd.DataFrame(
        {
            "color": rng.integers(0, 3, n),
            "pclass": rng.integers(1, 4, n),
            "age": rng.uniform(20, 80, n),
            "const": np.full(n, 7.0),
        }
    )
    df.loc[:2, "color"] = [0, 1, 2]
    df.loc[:2, "pclass"] = [1, 2, 3]
    df["class"] = ((df["pclass"] == 1) | (df["age"] < 40)).astype(int)
    df["Split"] = ["train"] * 40 + ["test"] * 10
    path = tmp_path / "discrete.csv"
    df.to_csv(path, index=False)
    return path


def _make_data_threshold_tree(path, max_depth, n_thresholds=4, mode="data"):
    return Tree(
        max_depth=max_depth,
        node_type="mixed",
        data_path=str(path),
        threshold_mode=mode,
        node_kwargs={"categorical_features": ["color"], "n_thresholds": n_thresholds},
    )


def _terminal_states(env):
    """All terminal states reachable by a DFS over the valid forward actions."""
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
    return list(states.values())


def test__data_thresholds__midpoints_of_distinct_values():
    assert np.allclose(Tree._data_thresholds(np.array([1, 2, 3, 3, 1]), 9), [1.5, 2.5])
    assert len(Tree._data_thresholds(np.full(5, 7.0), 9)) == 0


def test__data_thresholds__capped_at_quantiles():
    values = np.arange(100, dtype=float)
    thresholds = Tree._data_thresholds(values, 4)
    assert len(thresholds) == 4
    assert np.all(np.diff(thresholds) > 0)
    # Close to the 20/40/60/80% quantiles
    assert np.allclose(thresholds, [19.5, 39.5, 59.5, 79.5], atol=1.0)


def test__data_thresholds__repeated_values_still_get_n_thresholds():
    # 90 zeros, then 1..10: every quantile up to 0.9 is closest to the first
    # midpoint (0.5), but each takes a different free midpoint
    values = np.concatenate([np.zeros(90), np.arange(1, 11)]).astype(float)
    thresholds = Tree._data_thresholds(values, 4)
    assert len(thresholds) == 4
    assert len(np.unique(thresholds)) == 4
    assert np.allclose(thresholds, [0.5, 1.5, 2.5, 3.5])


def test__data_thresholds__per_feature_values(discrete_csv):
    env = _make_data_threshold_tree(discrete_csv, 1)
    node = env.node_env
    assert node.has_feature_thresholds
    # pclass 1, 2, 3 scales to 0, 0.5, 1: two thresholds, one per gap
    assert np.allclose(node.feature_threshold_values(2), [0.25, 0.75])
    assert len(node.feature_threshold_values(3)) == 4  # age, capped
    assert len(node.feature_threshold_values(4)) == 0  # const


def test__data_thresholds__requires_mixed_node_and_data(discrete_csv):
    with pytest.raises(ValueError):
        Tree(
            max_depth=1,
            node_type="mixed",
            threshold_mode="data",
            node_kwargs={
                "features": FEATURES,
                "categorical_features": CATEGORICAL,
                "n_categories": N_CATEGORIES,
            },
        )


def test__data_thresholds__constant_feature_cannot_be_chosen(discrete_csv):
    env = _make_data_threshold_tree(discrete_csv, 1)
    for state in _terminal_states(env):
        assert env.node_env.get_feature(state[0]) != 4


def test__data_thresholds__every_depth1_tree_is_a_distinct_split(discrete_csv):
    """With data thresholds, no two depth-1 trees split the training data alike."""
    env = _make_data_threshold_tree(discrete_csv, 1)
    states = _terminal_states(env)
    splits = set()
    for state in states:
        feature = env.node_env.get_feature(state[0])
        leaves = env._route_samples(state, env.X_train)
        left = frozenset(leaves.get(1, []))
        assert 0 < len(left) < len(env.X_train)  # no empty side
        splits.add((feature, left))
    assert len(splits) == len(states)
    # color: 2^(3-1) - 1 = 3 subsets, pclass: 2, age: 4, const: 0
    assert len(states) == 3 + 2 + 4


def test__data_thresholds__grid_has_duplicate_splits(discrete_csv):
    """The shared grid (default) gives several thresholds for the same pclass split."""
    env = Tree(
        max_depth=1,
        node_type="mixed",
        data_path=str(discrete_csv),
        node_kwargs={"categorical_features": ["color"], "n_thresholds": 4},
    )
    pclass_splits = []
    for state in _terminal_states(env):
        if env.node_env.get_feature(state[0]) == 2:
            leaves = env._route_samples(state, env.X_train)
            pclass_splits.append(frozenset(leaves.get(1, [])))
    assert len(pclass_splits) > len(set(pclass_splits))


def _tree_partition(env, state):
    """Structure and data partition of a tree: (node, feature, left samples) per node."""
    idx = env._node_sample_indices(state)
    parts = []
    for k in env._get_done_nodes(state):
        left = env.left_child_idx(k)
        left_idx = idx.get(left)
        if left_idx is None:  # leaf children beyond max depth
            feature = env.node_env.get_feature(state[k])
            split = env.get_split_value(k, state)
            values = env.X_train[idx[k], feature - 1]
            mask = np.asarray(env.goes_left(values, split, feature), dtype=bool)
            left_idx = idx[k][mask]
        parts.append(
            (k, env.node_env.get_feature(state[k]), frozenset(left_idx.tolist()))
        )
    return frozenset(parts)


@pytest.mark.parametrize("mode", ["data", "node"])
def test__data_thresholds__depth2_no_empty_leaf_and_distinct_partitions(
    discrete_csv, mode
):
    env = _make_data_threshold_tree(discrete_csv, 2, n_thresholds=3, mode=mode)
    states = _terminal_states(env)
    partitions = set()
    for state in states:
        leaves = env._route_samples(state, env.X_train)
        assert all(len(v) > 0 for v in leaves.values()), leaves
        partitions.add(_tree_partition(env, state))
    assert len(partitions) == len(states)


def test__data_thresholds__child_cannot_reuse_ancestor_threshold(discrete_csv):
    # 9 thresholds: the threshold Choice must not have the size of the feature
    # Choice (4), or both stages share one action index
    env = _make_data_threshold_tree(discrete_csv, 2, n_thresholds=9)
    env.reset()
    # Root: pclass <= 0.25 (pclass == 1 on the left)
    _build_numeric(env, 0, 2, 1)
    available, valid = env._get_data_split_options(1, env.state)
    assert valid[1] == set()  # a single pclass value left: no pclass split
    available, valid = env._get_data_split_options(2, env.state)
    assert valid[1] == {2}  # right: only pclass <= 0.75 is left


AGES = np.array([22, 25, 31, 38, 44, 51, 57, 63, 70, 78], dtype=float)


def _make_ages_tree(mode, max_depth=2, n_thresholds=4):
    """One numeric feature (the ages above) and one binary categorical one."""
    X = np.stack([AGES, np.arange(len(AGES)) % 2], axis=1)
    return Tree(
        max_depth=max_depth,
        node_type="mixed",
        X_train=X,
        y_train=(AGES < 40).astype(int),
        threshold_mode=mode,
        node_kwargs={
            "features": ["age", "flag"],
            "categorical_features": ["flag"],
            "n_thresholds": n_thresholds,
        },
    )


def _scaled(ages):
    return (np.asarray(ages, dtype=float) - AGES.min()) / (AGES.max() - AGES.min())


def test__node_thresholds__computed_from_the_node_samples():
    env = _make_ages_tree("node")
    env.reset()
    # Root: 9 midpoints, 4 kept at the 20/40/60/80% quantiles: 28, 41, 54, 66.5
    _, root_valid = env._get_data_split_options(0, env.state)
    assert root_valid[0] == {1, 2, 3, 4}
    _build_numeric(env, 0, 1, 2)  # age <= 41
    assert np.isclose(env.get_split_value(0, env.state), _scaled(41))
    # Left child (22, 25, 31, 38): its own 3 midpoints, all valid
    key, idx = env._path_samples(1, env.state)
    assert sorted(AGES[idx]) == [22, 25, 31, 38]
    assert np.allclose(env._node_candidates(key, idx)[0], _scaled([23.5, 28, 34.5]))
    _, valid = env._get_data_split_options(1, env.state)
    assert valid[0] == {1, 2, 3}
    # Right child (44 ... 78): 5 midpoints, 4 kept at its own quantiles
    _, valid = env._get_data_split_options(2, env.state)
    assert valid[0] == {1, 2, 3, 4}


def test__node_thresholds__same_option_differs_by_node():
    env = _make_ages_tree("node")
    env.reset()
    _build_numeric(env, 0, 1, 2)  # age <= 41
    _build_numeric(env, 1, 1, 1)  # left: option 1 -> 23.5
    _build_numeric(env, 2, 1, 1)  # right: option 1 -> its own first candidate
    assert np.isclose(env.get_split_value(1, env.state), _scaled(23.5))
    assert env.get_split_value(2, env.state) > _scaled(41)
    with pytest.raises(RuntimeError):
        env.node_env.get_threshold(env.state[1])


def test__node_thresholds__grid_and_data_cannot_split_22_from_25():
    """The finest split of the left child exists only with per-node thresholds."""
    for mode, expected in [("data", False), ("node", True)]:
        env = _make_ages_tree(mode)
        found = False
        for state in _terminal_states(env):
            # Trees that only split on age
            if any(
                env.node_env.get_feature(state[k]) != 1
                for k in env._get_done_nodes(state)
            ):
                continue
            leaves = env._route_samples(state, env.X_train)
            if any(sorted(AGES[v]) == [22] for v in leaves.values()):
                found = True
                break
        assert found == expected, mode


def test__node_thresholds__env_proxy_and_eval_route_alike(discrete_csv):
    from gflownet.envs.tree.eval_tree import route_to_leaves

    env = _make_data_threshold_tree(discrete_csv, 2, n_thresholds=3, mode="node")
    states = _terminal_states(env)
    states = states[:: max(1, len(states) // 50)]  # about 50 trees
    # Test data: the thresholds still come from the training samples
    X_test = env.X_test
    for state in states:
        env_leaves = env._route_samples(state, X_test)
        proxy_leaves = _route_samples_to_leaves(env, state, X_test)
        eval_leaves = route_to_leaves(state, X_test, env)
        expected = {k: sorted(v) for k, v in env_leaves.items() if len(v)}
        assert {k: sorted(v) for k, v in proxy_leaves.items() if len(v)} == expected
        assert {
            k: sorted(v.tolist()) for k, v in eval_leaves.items() if len(v)
        } == expected


def test__test__top_trees_ranked_by_log_posterior():
    """Tree.test picks the top-1 tree by log-posterior when it is given, and by
    train accuracy otherwise."""
    env = _make_ages_tree("node", max_depth=1)
    states = _terminal_states(env)
    accs = np.array(
        [
            env.test([s], top_k_trees=1, plot_top_k=False, seed=0)["metrics"][
                "train_top_1_acc"
            ]
            for s in states
        ]
    )
    assert accs.max() > accs.min()
    # The leaf probabilities are drawn in order from the seed, so the tree
    # checked is put first: its draw is then the same as when tested alone.
    worst, best = int(np.argmin(accs)), int(np.argmax(accs))
    order = [worst] + [i for i in range(len(states)) if i != worst]
    # Give the least accurate tree the highest log-posterior
    log_posteriors = np.zeros(len(states))
    log_posteriors[0] = 1.0
    metrics = env.test(
        [states[i] for i in order],
        top_k_trees=1,
        plot_top_k=False,
        seed=0,
        log_posteriors=log_posteriors,
    )["metrics"]
    assert metrics["train_top_1_acc"] == accs[worst]
    assert metrics["top_1_log_posterior"] == 1.0
    assert np.isclose(metrics["mean_log_posterior"], 1.0 / len(states))
    # Without log-posteriors: the most accurate tree
    order = [best] + [i for i in range(len(states)) if i != best]
    metrics = env.test(
        [states[i] for i in order], top_k_trees=1, plot_top_k=False, seed=0
    )["metrics"]
    assert metrics["train_top_1_acc"] == accs[best]
    assert "top_1_log_posterior" not in metrics
    with pytest.raises(ValueError):
        env.test(states, top_k_trees=1, log_posteriors=np.zeros(len(states) + 1))


def test__node_thresholds__require_mixed_node_and_data():
    with pytest.raises(ValueError):
        Tree(
            max_depth=1,
            node_type="mixed",
            threshold_mode="node",
            node_kwargs={
                "features": FEATURES,
                "categorical_features": CATEGORICAL,
                "n_categories": N_CATEGORIES,
            },
        )
    with pytest.raises(ValueError):
        Tree(max_depth=1, node_type="mixed", threshold_mode="bad")


@pytest.fixture
def env_node_thresholds_depth2(discrete_csv):
    return _make_data_threshold_tree(discrete_csv, 2, n_thresholds=9, mode="node")


@pytest.fixture
def env_data_thresholds_depth2(discrete_csv):
    return _make_data_threshold_tree(discrete_csv, 2)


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


class TestTreeMixedDataThresholdsDepth2(common.BaseTestsContinuous):
    @pytest.fixture(autouse=True)
    def setup(self, env_data_thresholds_depth2):
        self.env = env_data_thresholds_depth2
        self.repeats = _REPEATS
        self.n_states = _N_STATES
        self.batch_size = _BATCH_SIZE


class TestTreeMixedNodeThresholdsDepth2(common.BaseTestsContinuous):
    @pytest.fixture(autouse=True)
    def setup(self, env_node_thresholds_depth2):
        self.env = env_node_thresholds_depth2
        self.repeats = _REPEATS
        self.n_states = _N_STATES
        self.batch_size = _BATCH_SIZE

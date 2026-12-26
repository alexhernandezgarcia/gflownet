"""
Tests for continuous thresholds in mixed trees (``threshold_mode="cube"``):
numeric features split with ``x <= t``, ``t`` sampled by a ContinuousCube and
rescaled to the bounds of the node, and categorical features with ``x in L``,
in the same tree; with ``mask_empty_splits``, every split sends training
samples to both sides.
"""

from copy import deepcopy

import common
import numpy as np
import pandas as pd
import pytest

from gflownet.envs.tree.mixed_node import DecisionTreeNodeMixed
from gflownet.envs.tree.tree import Tree
from gflownet.proxy.tree import _route_samples_to_leaves
from gflownet.utils.common import tbool

FEATURES = ["color", "age", "shape"]
CATEGORICAL = ["color", "shape"]
N_CATEGORIES = [3, None, 2]
COLOR, AGE, SHAPE = 1, 2, 3  # 1-based feature Choice indices


@pytest.fixture
def cube_node():
    return DecisionTreeNodeMixed(
        features=FEATURES,
        categorical_features=CATEGORICAL,
        n_categories=N_CATEGORIES,
        continuous_thresholds=True,
    )


@pytest.fixture
def data_csv(tmp_path):
    """color: categorical (3); pclass: 1-3; age: continuous; const: one value."""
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
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _make_cube_tree(path, max_depth, mask_empty_splits=False):
    return Tree(
        max_depth=max_depth,
        node_type="mixed",
        data_path=str(path),
        threshold_mode="cube",
        mask_empty_splits=mask_empty_splits,
        node_kwargs={"categorical_features": ["color"]},
    )


def _sample_terminal_states(env, n, seed=0):
    """n terminal states sampled with random forward actions."""
    np.random.seed(seed)
    states = []
    for _ in range(n):
        env.reset()
        while not env.done:
            env.step_random()
        states.append(deepcopy(env.state))
    return states


def _numeric_nodes(env, state):
    """(node, 1-based feature, threshold) of the done numeric nodes."""
    out = []
    for k in env._get_done_nodes(state):
        feature = env.node_env.get_feature(state[k])
        if not env.is_categorical_feature(feature):
            out.append((k, feature, env.get_split_value(k, state)))
    return out


def _has_empty_leaf(env, state):
    """
    True if a done node sends all the training samples that reach it to one
    side (or receives none), i.e. the tree has a leaf without samples.
    ``_route_samples`` cannot tell: it only lists the leaves that samples reach.
    """
    for k in env._get_done_nodes(state):
        _, idx = env._path_samples(k, state)
        feature = env.node_env.get_feature(state[k])
        left = np.asarray(
            env.goes_left(
                env.X_train[idx, feature - 1], env.get_split_value(k, state), feature
            ),
            dtype=bool,
        )
        if not 0 < left.sum() < len(idx):
            return True
    return False


# Node


def test__node__cube_stage_and_no_threshold_options(cube_node):
    assert cube_node.continuous
    assert cube_node.continuous_thresholds
    assert cube_node.threshold_env.continuous
    cube_node.reset()
    assert cube_node.get_threshold_option() is None


def test__node__continuous_excludes_discrete_threshold_options():
    with pytest.raises(AssertionError):
        DecisionTreeNodeMixed(
            features=["a", "b"],
            continuous_thresholds=True,
            relative_thresholds=True,
        )
    with pytest.raises(AssertionError):
        DecisionTreeNodeMixed(
            features=["a", "b"],
            continuous_thresholds=True,
            feature_thresholds=[[0.5], [0.5]],
        )


def test__node__rescale_roundtrip_numeric_only(cube_node):
    numeric = {"_active": 1, 0: [AGE], 1: [0.25], 2: [0] * cube_node.max_categories}
    rescaled = cube_node.apply_threshold_rescale(deepcopy(numeric), 0.2, 0.6)
    assert rescaled[1][0] == pytest.approx(0.2 + 0.25 * 0.4)
    back = cube_node.unapply_threshold_rescale(deepcopy(rescaled), 0.2, 0.6)
    assert back[1][0] == pytest.approx(0.25)
    # Full range: unchanged
    same = cube_node.apply_threshold_rescale(deepcopy(numeric), 0.0, 1.0)
    assert same[1][0] == pytest.approx(0.25)
    # Categorical node: never rescaled
    categorical = {"_active": 2, 0: [COLOR], 1: [-1], 2: [1, 0, 0]}
    assert cube_node.apply_threshold_rescale(deepcopy(categorical), 0.2, 0.6) == (
        categorical
    )


def test__node__readable_roundtrip_with_float_threshold(cube_node):
    state = {"_active": 1, 0: [AGE], 1: [0.3712], 2: [0] * cube_node.max_categories}
    readable = cube_node.state2readable(state)
    assert readable == "Stage: 1; Feature: age; Threshold: 0.3712"
    assert cube_node.readable2state(readable)[1] == [pytest.approx(0.3712)]


def test__node__discrete_mode_unchanged():
    node = DecisionTreeNodeMixed(
        features=FEATURES,
        categorical_features=CATEGORICAL,
        n_categories=N_CATEGORIES,
        n_thresholds=4,
    )
    assert not node.continuous
    assert not node.continuous_thresholds
    state = {"_active": 1, 0: [AGE], 1: [2], 2: [0] * node.max_categories}
    assert node.get_threshold(state) == pytest.approx(0.4)
    # The discrete node does not rescale (its thresholds are masked instead)
    assert node.apply_threshold_rescale(deepcopy(state), 0.2, 0.6) == state


# Tree: options


def test__tree__cube_requires_mixed_node():
    with pytest.raises(ValueError):
        Tree(
            max_depth=2,
            node_type="discrete_choice",
            threshold_mode="cube",
            node_kwargs={"features": ["a", "b"]},
        )


def test__tree__mask_requires_cube_and_data(data_csv):
    with pytest.raises(ValueError):
        Tree(
            max_depth=2,
            node_type="mixed",
            data_path=str(data_csv),
            threshold_mode="data",
            mask_empty_splits=True,
            node_kwargs={"categorical_features": ["color"]},
        )
    with pytest.raises(ValueError):
        Tree(
            max_depth=2,
            node_type="mixed",
            threshold_mode="cube",
            mask_empty_splits=True,
            node_kwargs={
                "features": FEATURES,
                "categorical_features": CATEGORICAL,
                "n_categories": N_CATEGORIES,
            },
        )


def test__tree__cube_without_data():
    env = Tree(
        max_depth=2,
        node_type="mixed",
        threshold_mode="cube",
        node_kwargs={
            "features": FEATURES,
            "categorical_features": CATEGORICAL,
            "n_categories": N_CATEGORIES,
        },
    )
    assert env.continuous
    assert not env.data_constrained
    for state in _sample_terminal_states(env, 20):
        assert env.isclose(state, state)


# Tree: thresholds and routing


def test__tree__thresholds_are_continuous_and_within_ancestor_bounds(data_csv):
    env = _make_cube_tree(data_csv, 3)
    thresholds = []
    for state in _sample_terminal_states(env, 200):
        for k, feature, t in _numeric_nodes(env, state):
            lower, upper = env._get_threshold_bounds(k, state)
            assert lower - 1e-9 <= t <= upper + 1e-9
            thresholds.append(t)
    # Not a grid: many distinct values
    assert len(set(np.round(thresholds, 9))) > 0.9 * len(thresholds)


def test__tree__child_on_same_feature_is_rescaled_into_parent_side(data_csv):
    env = _make_cube_tree(data_csv, 3)
    found = 0
    for state in _sample_terminal_states(env, 300, seed=1):
        nodes = {k: (f, t) for k, f, t in _numeric_nodes(env, state)}
        for k, (f, t) in nodes.items():
            parent = env.parent_idx(k) if k > 0 else None
            if parent in nodes and nodes[parent][0] == f:
                found += 1
                if k == env.left_child_idx(parent):
                    assert t <= nodes[parent][1] + 1e-9
                else:
                    assert t >= nodes[parent][1] - 1e-9
    assert found > 0


def test__tree__routing_env_and_proxy_agree(data_csv):
    env = _make_cube_tree(data_csv, 2)
    for state in _sample_terminal_states(env, 30):
        env_leaves = env._route_samples(state, env.X_train)
        proxy_leaves = _route_samples_to_leaves(env, state, env.X_train)
        assert {k: sorted(v) for k, v in env_leaves.items()} == {
            k: sorted(v) for k, v in proxy_leaves.items()
        }


def test__tree__without_mask_empty_leaves_are_possible(data_csv):
    env = _make_cube_tree(data_csv, 3)
    states = _sample_terminal_states(env, 300, seed=2)
    assert any(_has_empty_leaf(env, state) for state in states)


# Tree: masking of empty splits


def test__mask__no_empty_leaf(data_csv):
    env = _make_cube_tree(data_csv, 3, mask_empty_splits=True)
    assert env.data_constrained
    for state in _sample_terminal_states(env, 300, seed=3):
        assert not _has_empty_leaf(env, state), env.state2readable(state)


def test__mask__bounds_are_the_range_of_the_node_samples(data_csv):
    env = _make_cube_tree(data_csv, 3, mask_empty_splits=True)
    checked = 0
    for state in _sample_terminal_states(env, 100, seed=4):
        for k, feature, t in _numeric_nodes(env, state):
            _, idx = env._path_samples(k, state)
            values = env.X_train[idx, feature - 1]
            lower, upper = env._get_threshold_bounds(k, state)
            assert lower == pytest.approx(values.min())
            assert upper == pytest.approx(values.max())
            assert values.min() - 1e-9 <= t <= values.max() + 1e-9
            checked += 1
    assert checked > 0


def test__mask__constant_feature_cannot_be_chosen(data_csv):
    env = _make_cube_tree(data_csv, 2, mask_empty_splits=True)
    const = env.node_env.features.index("const") + 1
    for state in _sample_terminal_states(env, 100, seed=5):
        for k in env._get_done_nodes(state):
            assert env.node_env.get_feature(state[k]) != const


def test__mask__unmasked_tree_can_choose_constant_feature(data_csv):
    env = _make_cube_tree(data_csv, 2)
    const = env.node_env.features.index("const") + 1
    chosen = any(
        env.node_env.get_feature(state[k]) == const
        for state in _sample_terminal_states(env, 100, seed=5)
        for k in env._get_done_nodes(state)
    )
    assert chosen


def test__mask__categorical_split_uses_present_categories(data_csv):
    env = _make_cube_tree(data_csv, 3, mask_empty_splits=True)
    color = env.node_env.features.index("color") + 1
    for state in _sample_terminal_states(env, 200, seed=6):
        for k in env._get_done_nodes(state):
            if env.node_env.get_feature(state[k]) != color:
                continue
            _, idx = env._path_samples(k, state)
            present = set(env.X_train[idx, color - 1].astype(int))
            left = env.node_env.get_split_categories(state[k])
            assert left <= present and 0 < len(left) < len(present)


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


class TestMixedCubeNode(common.BaseTestsContinuous):
    """
    As for the discrete mixed node (test_tree_mixed_node.py), a done node is
    undone with the EOS of its split stage (the cube EOS for a numeric
    feature, the subset STOP for a categorical one), not with ``env.eos``: the
    generic test that assumes ``env.eos`` is replaced by the same check with
    that action.
    """

    @pytest.fixture(autouse=True)
    def setup(self, cube_node):
        self.env = cube_node
        self.repeats = {"test__state2readable__is_reversible": 20}
        self.n_states = {}

    def _done_states(self, n=20):
        states = []
        for seed in range(n):
            np.random.seed(seed)
            self.env.reset()
            while not self.env.done:
                self.env.step_random()
            states.append(deepcopy(self.env.state))
        return states

    def test__sample_actions__backward__returns_eos_if_done(self):
        for state in self._done_states():
            self.env.set_state(deepcopy(state), done=True)
            mask = self.env.get_mask_invalid_actions_backward()
            policy = self.env.random_policy_output.clone().unsqueeze(0)
            actions = self.env.sample_actions_batch(
                policy,
                tbool([mask], device=self.env.device),
                [state],
                is_backward=True,
            )
            assert actions[0] == self.env._terminal_eos(state)


class TestTreeMixedCubeDepth2(common.BaseTestsContinuous):
    @pytest.fixture(autouse=True)
    def setup(self, data_csv):
        self.env = _make_cube_tree(data_csv, 2)
        self.repeats = _REPEATS
        self.n_states = _N_STATES
        self.batch_size = _BATCH_SIZE


class TestTreeMixedCubeMaskedDepth2(common.BaseTestsContinuous):
    @pytest.fixture(autouse=True)
    def setup(self, data_csv):
        self.env = _make_cube_tree(data_csv, 2, mask_empty_splits=True)
        self.repeats = _REPEATS
        self.n_states = _N_STATES
        self.batch_size = _BATCH_SIZE

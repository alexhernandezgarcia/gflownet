"""
Tests for the mixed decision tree node (numeric + categorical features), on its
own (not yet inside a Tree).

- ``DecisionTreeNodeMixed(features, categorical_features, n_categories,
  n_thresholds)`` is a Stack of three stages: 0 = feature Choice, 1 = threshold
  Choice (numeric features), 2 = SubsetSequential (categorical features).
- numeric feature:     stage 0 -> stage 1 -> done (the threshold EOS ends the node)
- categorical feature: stage 0 -> stage 2 -> done (stage 1 is skipped)
- Action format: ``(stage unique index, option)``; options are 1-based, -1 is the
  stage EOS.
"""

from copy import deepcopy

import common
import numpy as np
import pytest

from gflownet.envs.tree.mixed_node import DecisionTreeNodeMixed

FEATURES = ["color", "age", "shape"]
CATEGORICAL = ["color", "shape"]
N_CATEGORIES = [4, None, 2]  # color: 4 categories, age: numeric, shape: 2
N_THRESHOLDS = 5

COLOR, AGE, SHAPE = 1, 2, 3  # 1-based feature Choice indices


def _node(**kwargs):
    params = dict(
        features=FEATURES,
        categorical_features=CATEGORICAL,
        n_categories=N_CATEGORIES,
        n_thresholds=N_THRESHOLDS,
    )
    params.update(kwargs)
    return DecisionTreeNodeMixed(**params)


@pytest.fixture
def node():
    return _node()


@pytest.fixture
def node_same_action_spaces():
    # 3 features and 3 thresholds: the feature and threshold Choices have the
    # same action space, so they share a unique env (and a policy head)
    return _node(n_thresholds=3)


def _act(node, stage, option):
    """Padded action of ``stage`` (0, 1, 2) with a 1-based option or -1 (EOS)."""
    return node._pad_action((option,), node._get_unique_idx_of_subenv(stage))


def _run(node, actions):
    for stage, option in actions:
        _, _, valid = node.step(_act(node, stage, option))
        assert valid, (stage, option, node.state)


def _all_trajectories(node):
    """Every complete trajectory from the source (DFS over valid actions)."""
    out = []

    def dfs(state, done, traj):
        node.set_state(deepcopy(state), done)
        if done:
            out.append((deepcopy(state), traj))
            return
        for a in node.get_valid_actions():
            node.set_state(deepcopy(state), done)
            _, _, valid = node.step(a)
            assert valid
            dfs(deepcopy(node.state), node.done, traj + [a])

    dfs(deepcopy(node.source), False, [])
    return out


# Construction


def test__init__stages_and_feature_types(node):
    assert node.n_subenvs == 3
    assert node.categorical_indices == [0, 2]
    assert node.n_categories == [4, 0, 2]
    assert node.max_categories == 4
    assert [node.is_categorical_feature(f) for f in (COLOR, AGE, SHAPE)] == [
        True,
        False,
        True,
    ]
    assert node.is_categorical is False and node.is_mixed is True


def test__init__categorical_features_by_index():
    assert _node(categorical_features=[0, 2]).categorical_indices == [0, 2]


def test__init__all_numeric_and_all_categorical():
    numeric = _node(categorical_features=[], n_categories=None)
    assert numeric.categorical_indices == [] and numeric.max_categories == 1
    categorical = _node(categorical_features=FEATURES, n_categories=[4, 3, 2])
    assert categorical.categorical_indices == [0, 1, 2]


def test__init__missing_n_categories_raises():
    with pytest.raises(AssertionError):
        _node(n_categories=None)


@pytest.mark.parametrize("n_categories", [[4, None, None], [None, None, 2]])
def test__init__n_categories_missing_categorical_raises(n_categories):
    with pytest.raises(AssertionError, match="n_categories is missing for"):
        _node(n_categories=n_categories)


# Forward trajectories


def test__numeric_node__uses_stage_1_then_done(node):
    node.reset()
    _run(node, [(0, AGE), (0, -1)])
    assert node.state["_active"] == 1
    _run(node, [(1, 2)])
    assert not node.done
    _run(node, [(1, -1)])
    assert node.done
    assert node.state["_active"] == 1
    assert node.state[2] == node.category.source  # stage 2 untouched
    assert node.get_feature() == AGE
    assert np.isclose(node.get_threshold(), node.threshold_values[1])


def test__categorical_node__skips_stage_1(node):
    node.reset()
    _run(node, [(0, COLOR), (0, -1)])
    assert node.state["_active"] == 2  # jumped over stage 1
    _run(node, [(2, 1), (2, 3), (2, -1)])  # L = {red, green}
    assert node.done
    assert node.state["_active"] == 2
    assert node.state[1] == node.threshold.source  # stage 1 untouched
    assert node.get_threshold() == 0b101
    assert node.get_split_categories() == {0, 2}


def test__numeric_stage_actions_invalid_for_categorical_feature(node):
    node.reset()
    _run(node, [(0, COLOR), (0, -1)])
    assert all(
        a[0] == node._get_unique_idx_of_subenv(2) for a in node.get_valid_actions()
    )
    _, _, valid = node.step(_act(node, 1, 1))
    assert not valid


def test__subset_actions_invalid_for_numeric_feature(node):
    node.reset()
    _run(node, [(0, AGE), (0, -1)])
    assert all(
        a[0] == node._get_unique_idx_of_subenv(1) for a in node.get_valid_actions()
    )


# Backward


@pytest.mark.parametrize(
    "actions",
    [
        [(0, AGE), (0, -1), (1, 4), (1, -1)],
        [(0, COLOR), (0, -1), (2, 1), (2, 2), (2, -1)],
        [(0, SHAPE), (0, -1), (2, 1), (2, -1)],
    ],
)
def test__backward__single_parent_back_to_source(node, actions):
    node.reset()
    _run(node, actions)
    for stage, option in reversed(actions):
        parents, parent_actions = node.get_parents()
        assert len(parents) == 1
        assert parent_actions[0] == _act(node, stage, option)
        assert node.get_valid_actions(backward=True) == [_act(node, stage, option)]
        _, _, valid = node.step_backwards(_act(node, stage, option))
        assert valid
        assert node.state == parents[0]
    assert node.is_source()


def test__done_numeric_node__parent_action_is_threshold_eos(node):
    node.reset()
    _run(node, [(0, AGE), (0, -1), (1, 1), (1, -1)])
    _, actions = node.get_parents()
    assert actions == [_act(node, 1, -1)]
    assert actions[0] != node.eos  # the Stack's EOS is the subset STOP


def test__backward_from_set_done_state_then_other_feature_type(node):
    # A done numeric node set from outside (all sub-env done flags True), undone
    # back to stage 0, then a categorical feature: the subset stage must start
    # not done
    node.reset()
    _run(node, [(0, AGE), (0, -1), (1, 1), (1, -1)])
    state = deepcopy(node.state)
    node.set_state(state, done=True)
    for a in [
        _act(node, 1, -1),
        _act(node, 1, 1),
        _act(node, 0, -1),
        _act(node, 0, AGE),
    ]:
        _, _, valid = node.step_backwards(a)
        assert valid
    assert node.is_source()
    _run(node, [(0, SHAPE), (0, -1), (2, 1), (2, -1)])
    assert node.done


# Counting: one trajectory per split


def test__every_split_reached_by_one_trajectory(node):
    trajs = _all_trajectories(node)
    splits = {(node.get_feature(s), node.get_threshold(s)) for s, _ in trajs}
    # age: 5 thresholds; color: 2^(4-1) - 1 = 7 subsets; shape: 1
    assert len(splits) == N_THRESHOLDS + 7 + 1
    assert len(trajs) == len(splits)


def test__counts_with_shared_unique_env(node_same_action_spaces):
    node = node_same_action_spaces
    assert node._get_unique_idx_of_subenv(0) == node._get_unique_idx_of_subenv(1)
    trajs = _all_trajectories(node)
    assert len(trajs) == 3 + 7 + 1


@pytest.mark.parametrize("fixture", ["node", "node_same_action_spaces"])
def test__done_state_restored_on_fresh_node_steps_back_to_source(fixture, request):
    # Restoring a done node with set_state(done=True), as the Tree and replay
    # buffers do, must allow undoing it: the terminal EOS of the split stage
    # (threshold EOS or subset STOP) must be valid backwards, and so on down to
    # the source. Each split has a single trajectory, so going back must retrace
    # it exactly. Also covers the case where the feature and threshold stages
    # share a unique env.
    node = request.getfixturevalue(fixture)
    for done_state, traj in _all_trajectories(node):
        fresh = _node(n_thresholds=node.n_thresholds)
        fresh.set_state(deepcopy(done_state), done=True)
        backward = []
        while not fresh.is_source():
            actions = fresh.get_valid_actions(backward=True)
            assert len(actions) == 1, (fresh.state, actions)
            _, _, valid = fresh.step_backwards(actions[0])
            assert valid, (fresh.state, actions[0])
            backward.append(actions[0])
        assert backward[::-1] == traj


# Constraints from the Tree


def test__available_categories_mask_features(node):
    node.reset()
    node.set_available_categories([{1, 3}, set(), {0}])  # shape has 1 category left
    valid = {a[-1] for a in node.get_valid_actions()}
    assert valid == {COLOR, AGE}
    _run(node, [(0, COLOR), (0, -1)])
    assert node.get_valid_actions() == [_act(node, 2, 2)]  # forced min(A) = 1


def test__threshold_bounds_mask_thresholds(node):
    node.reset()
    lo, hi = node.threshold_values[1], node.threshold_values[3]
    node.set_threshold_bounds(lo, hi)
    _run(node, [(0, AGE), (0, -1)])
    valid = {a[-1] for a in node.get_valid_actions()}
    assert valid == {2, 3, 4}
    node.clear_threshold_bounds()
    assert {a[-1] for a in node.get_valid_actions()} == {1, 2, 3, 4, 5}


def test__can_split():
    node = _node()
    assert node.can_split([set(), set(), set()])  # age is numeric
    categorical = _node(categorical_features=FEATURES, n_categories=[4, 3, 2])
    assert not categorical.can_split([{0}, {1}, set()])
    assert categorical.can_split([{0}, {1, 2}, set()])


# Routing and readable format


def test__goes_left_depends_on_feature_type(node):
    values = np.array([0, 1, 2, 3])
    assert list(node.goes_left(values, 0b0101, COLOR)) == [True, False, True, False]
    ages = np.array([0.1, 0.5, 0.9])
    assert list(node.goes_left(ages, 0.5, AGE)) == [True, True, False]


@pytest.mark.parametrize(
    "actions, readable",
    [
        ([], "Stage: 0; Feature: <pending>; Split: <pending>"),
        ([(0, AGE)], "Stage: 0; Feature: age; Threshold: <pending>"),
        ([(0, AGE), (0, -1)], "Stage: 1; Feature: age; Threshold: <pending>"),
        (
            [(0, AGE), (0, -1), (1, 3), (1, -1)],
            "Stage: 1; Feature: age; Threshold: 0.5000",
        ),
        ([(0, COLOR), (0, -1)], "Stage: 2; Feature: color; Subset: <pending>"),
        (
            [(0, COLOR), (0, -1), (2, 1), (2, 3), (2, -1)],
            "Stage: 2; Feature: color; Subset: 0,2",
        ),
    ],
)
def test__readable_roundtrip(node, actions, readable):
    node.reset()
    _run(node, actions)
    assert node.state2readable() == readable
    assert node.readable2state(readable) == node.state


# Generic environment tests
#
# Two generic tests assume that a done env is always undone with ``env.eos``.
# A mixed node ends with the EOS of its split stage instead (threshold EOS or
# subset STOP), so they are replaced by the same checks with that action.


class _MixedNodeGenericTests(common.BaseTestsDiscrete):
    def _done_states(self):
        return [s for s, _ in _all_trajectories(self.env)]

    def test__get_parents__returns_same_state_and_eos_if_done(self):
        for state in self._done_states():
            self.env.set_state(deepcopy(state), done=True)
            parents, actions = self.env.get_parents()
            assert all(self.env.equal(p, self.env.state) for p in parents)
            assert actions == [self.env._terminal_eos(state)]

    def test__sample_actions__backward__returns_eos_if_done(self):
        for state in self._done_states():
            self.env.set_state(deepcopy(state), done=True)
            assert self.env.get_valid_actions(backward=True) == [
                self.env._terminal_eos(state)
            ]


class TestMixedNode(_MixedNodeGenericTests):
    @pytest.fixture(autouse=True)
    def setup(self, node):
        self.env = node
        self.repeats = {
            "test__state2readable__is_reversible": 20,
            "test__get_logprobs__all_finite_in_random_forward_transitions": 10,
            "test__get_logprobs__all_finite_in_random_backward_transitions": 10,
        }
        self.n_states = {}


class TestMixedNodeSharedUniqueEnv(_MixedNodeGenericTests):
    @pytest.fixture(autouse=True)
    def setup(self, node_same_action_spaces):
        self.env = node_same_action_spaces
        self.repeats = {}
        self.n_states = {}

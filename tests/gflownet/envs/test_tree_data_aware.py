"""
Tests for the data-aware node features of the Tree environment
(``Tree(data_aware_features=True)``).

Each node block of the policy encoding is extended with statistics of the
training samples reaching that position: ``[n_v / N, class proportions]`` for
classification and ``[n_v / N, mean(y), std(y)]`` for regression.
"""

import common
import numpy as np
import pytest
import torch

from gflownet.envs.tree.regression_tree import RegressionTree
from gflownet.envs.tree.tree import Tree
from gflownet.policy.tree_transformer import TreeTransformerPolicy

N_CLASSES = 3


def _classification_data(n=120, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, n_features))
    y = rng.integers(0, N_CLASSES, size=n)
    return X, y


def _make_tree(data_aware=True, max_depth=3, node_type="continuous", **kwargs):
    X, y = _classification_data()
    return Tree(
        max_depth=max_depth,
        node_type=node_type,
        X_train=X,
        y_train=y,
        data_aware_features=data_aware,
        **kwargs,
    )


def _make_categorical_tree(max_depth=3):
    rng = np.random.default_rng(1)
    X = rng.integers(0, 4, size=(100, 3))
    y = rng.integers(0, 2, size=100)
    return Tree(
        max_depth=max_depth,
        node_type="categorical_sequential",
        X_train=X,
        y_train=y,
        data_aware_features=True,
    )


def _make_mixed_tree(max_depth=3):
    rng = np.random.default_rng(2)
    n = 100
    X = np.column_stack([rng.integers(0, 3, n), rng.random(n), rng.random(n)])
    y = rng.integers(0, 2, size=n)
    return Tree(
        max_depth=max_depth,
        node_type="mixed",
        X_train=X,
        y_train=y,
        node_kwargs={
            "features": ["color", "a", "b"],
            "categorical_features": ["color"],
            "n_thresholds": 9,
        },
        data_aware_features=True,
    )


def _make_regression_tree(max_depth=3):
    rng = np.random.default_rng(3)
    X = rng.random((100, 3))
    y = 5.0 * X[:, 0] + rng.normal(size=100)
    return RegressionTree(
        max_depth=max_depth, X_train=X, y_train=y, data_aware_features=True
    )


def _random_states(env, n_trajectories=10, seed=0):
    """Collects all states visited by several random forward trajectories."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    states = []
    for _ in range(n_trajectories):
        env.reset()
        states.append(env.copy_state(env.state))
        while not env.done:
            env.step_random()
            states.append(env.copy_state(env.state))
    return states


def _brute_force_reached(env, state):
    """
    For every position, the set of samples whose path from the root passes
    through it, computed one sample at a time.
    """
    reached = {}
    for i, x in enumerate(env.X_train):
        k = 0
        while True:
            reached.setdefault(k, set()).add(i)
            if not env._node_is_done(k, state):
                break
            feature_idx = env.node_env.get_feature(state[k])
            split_value = env.node_env.get_threshold(state[k])
            go_left = bool(
                np.asarray(
                    env.goes_left(
                        np.array([x[feature_idx - 1]]), split_value, feature_idx
                    )
                )[0]
            )
            k = env.left_child_idx(k) if go_left else env.right_child_idx(k)
            if k >= env.max_nodes:
                break
    return reached


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------


def test__disabled__policy_input_dim_is_unchanged():
    env = _make_tree(data_aware=False)
    assert env.data_feature_dim == 0
    assert env.per_node_policy_dim == 3 + env.node_env.policy_input_dim
    assert env.policy_input_dim == 1 + env.max_nodes * env.per_node_policy_dim


def test__classification__feature_dim_is_fraction_plus_classes():
    env = _make_tree()
    assert env.data_feature_dim == 1 + N_CLASSES
    assert env.per_node_policy_dim == 3 + env.node_env.policy_input_dim + 1 + N_CLASSES
    assert env.policy_input_dim == 1 + env.max_nodes * env.per_node_policy_dim


def test__regression__feature_dim_is_fraction_mean_std():
    env = _make_regression_tree()
    assert env.data_feature_dim == 3
    assert env.policy_input_dim == 1 + env.max_nodes * env.per_node_policy_dim


def test__raises_without_training_data():
    with pytest.raises(ValueError, match="data_aware_features"):
        Tree(
            max_depth=2,
            node_kwargs={"features": ["a", "b"]},
            data_aware_features=True,
        )


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def test__source__only_root_has_all_samples():
    env = _make_tree()
    features = env._node_data_features(env.source)
    class_props = np.bincount(env.y_train, minlength=N_CLASSES) / len(env.y_train)
    assert features[0, 0] == pytest.approx(1.0)
    assert np.allclose(features[0, 1:], class_props)
    assert np.all(features[1:] == 0.0)


@pytest.mark.parametrize(
    "make_env",
    [_make_tree, _make_categorical_tree, _make_mixed_tree, _make_regression_tree],
)
def test__sample_indices__match_brute_force_routing(make_env):
    env = make_env()
    for state in _random_states(env):
        indices = env._node_sample_indices(state)
        expected = _brute_force_reached(env, state)
        # Only positions that exist in the heap (children of the deepest
        # internal nodes are leaves without a slot)
        expected = {k: v for k, v in expected.items() if k < env.max_nodes}
        reached = {k: set(v.tolist()) for k, v in indices.items() if len(v) > 0}
        assert reached == expected


@pytest.mark.parametrize(
    "make_env", [_make_tree, _make_categorical_tree, _make_mixed_tree]
)
def test__classification__children_partition_parent(make_env):
    env = make_env()
    n_classes = env._n_classes_data
    for state in _random_states(env):
        features = env._node_data_features(state)
        n = len(env.X_train)
        for k in range(env.max_nodes):
            if not env._node_is_done(k, state):
                continue
            left, right = env.left_child_idx(k), env.right_child_idx(k)
            if right >= env.max_nodes:
                continue
            # Sample fractions add up
            assert features[left, 0] + features[right, 0] == pytest.approx(
                features[k, 0]
            )
            # Class counts add up
            counts = lambda j: features[j, 0] * n * features[j, 1 : 1 + n_classes]
            assert np.allclose(counts(left) + counts(right), counts(k))
        # Class proportions of a non-empty position sum to one
        nonempty = features[:, 0] > 0
        assert np.allclose(features[nonempty, 1:].sum(axis=1), 1.0)


def test__expandable_leaves__have_data_features():
    env = _make_tree()
    for state in _random_states(env):
        features = env._node_data_features(state)
        for k in env._get_expandable_leaves(state):
            reached = _brute_force_reached(env, state).get(k, set())
            assert features[k, 0] == pytest.approx(len(reached) / len(env.X_train))


def test__regression__values_are_mean_and_std():
    env = _make_regression_tree()
    for state in _random_states(env):
        features = env._node_data_features(state)
        for k, idx in env._node_sample_indices(state).items():
            if len(idx) == 0:
                continue
            y = env.y_train[idx]
            assert np.allclose(features[k], [len(idx) / 100, y.mean(), y.std()])


# ---------------------------------------------------------------------------
# states2policy and the Transformer policy
# ---------------------------------------------------------------------------


def test__states2policy__appends_features_after_node_encoding():
    env_plain = _make_tree(data_aware=False)
    env = _make_tree()
    states = _random_states(env, n_trajectories=5)
    plain = env_plain.states2policy(states)
    aware = env.states2policy(states)
    batch = len(states)
    d_plain = env_plain.per_node_policy_dim
    d_aware = env.per_node_policy_dim
    blocks_plain = plain[:, 1:].view(batch, env.max_nodes, d_plain)
    blocks_aware = aware[:, 1:].view(batch, env.max_nodes, d_aware)
    # Idle flag and original node blocks are unchanged
    assert torch.equal(plain[:, 0], aware[:, 0])
    assert torch.equal(blocks_plain, blocks_aware[:, :, :d_plain])
    # Appended features match the per-state computation
    expected = np.stack([env._node_data_features(s) for s in states])
    assert torch.allclose(
        blocks_aware[:, :, d_plain:],
        torch.as_tensor(expected, dtype=blocks_aware.dtype),
    )


@pytest.mark.parametrize("make_env", [_make_tree, _make_regression_tree])
def test__tree_transformer__runs_with_data_aware_features(make_env):
    env = make_env()
    policy = TreeTransformerPolicy(
        config={"d_model": 16, "n_layers": 1, "n_heads": 2},
        env=env,
        device="cpu",
        float_precision=32,
    )
    assert policy.per_node_dim == env.per_node_policy_dim
    states = _random_states(env, n_trajectories=3)
    out = policy(env.states2policy(states))
    assert out.shape == (len(states), env.policy_output_dim)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Common environment tests on a data-aware Tree
# ---------------------------------------------------------------------------


@pytest.fixture
def env_tree_data_aware():
    return _make_tree(max_depth=3)


class TestTreeDataAware(common.BaseTestsContinuous):
    """Common tests for a depth-3 Tree with data-aware features."""

    @pytest.fixture(autouse=True)
    def setup(self, env_tree_data_aware):
        self.env = env_tree_data_aware
        self.repeats = {
            "test__reset__state_is_source": 10,
            "test__forward_actions_have_nonzero_backward_prob": 10,
            "test__backward_actions_have_nonzero_forward_prob": 10,
            "test__trajectories_are_reversible": 10,
            "test__step_random__does_not_sample_invalid_actions_forward": 10,
            "test__step_random__does_not_sample_invalid_actions_backward": 10,
            "test__get_mask__is_consistent_regardless_of_inputs": 10,
            "test__get_valid_actions__is_consistent_regardless_of_inputs": 10,
            "test__sample_actions__get_logprobs__return_valid_actions_and_logprobs": 10,
            "test__get_parents_step_get_mask__are_compatible": 10,
            "test__sample_backwards_reaches_source": 10,
            "test__state2readable__is_reversible": 20,
            "test__gflownet_minimal_runs": 3,
        }
        self.n_states = {
            "test__backward_actions_have_nonzero_forward_prob": 3,
            "test__sample_backwards_reaches_source": 3,
            "test__get_logprobs__all_finite_in_random_forward_transitions": 10,
            "test__get_logprobs__all_finite_in_random_backward_transitions": 10,
        }
        self.batch_size = {
            "test__sample_actions__get_logprobs__batched_forward_trajectories": 10,
            "test__sample_actions__get_logprobs__batched_backward_trajectories": 10,
            "test__get_logprobs__all_finite_in_accumulated_forward_trajectories": 10,
            "test__gflownet_minimal_runs": 10,
        }

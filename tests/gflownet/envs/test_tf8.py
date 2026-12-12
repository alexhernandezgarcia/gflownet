"""
Tests for TF8Sequence (gflownet/envs/sequences/TF8_Sequence.py), the TF8 environment
built on BidirectionalSequence (gflownet/envs/sequences/bidirectional.py).

Actions: right (append) = (1, token), left (prepend) = (0, token), EOS = (-1, -1).
Tokens: A=1, C=2, T=3, G=4, padding = 0.
"""

import common
import numpy as np
import pytest
import torch

from gflownet.envs.sequences.dna import DNA
from gflownet.envs.sequences.TF8_Sequence import TF8Sequence
from gflownet.utils.common import tlong

EOS = (-1, -1)


@pytest.fixture
def env():
    return TF8Sequence(bidirectional=True, min_length=1, max_length=5, device="cpu")


@pytest.fixture
def env_append():
    return TF8Sequence(bidirectional=False, min_length=1, max_length=5, device="cpu")


def test__bidirectional_flag(env, env_append):
    assert env.bidirectional is True and not env.right_only
    assert env_append.bidirectional is False and env_append.right_only


def test__get_action_space__returns_expected(env, env_append):
    right = [(1, 1), (1, 2), (1, 3), (1, 4)]
    left = [(0, 1), (0, 2), (0, 3), (0, 4)]
    assert env.action_space == right + left + [EOS]
    assert env_append.action_space == right + [EOS]
    assert env.eos == EOS


@pytest.mark.parametrize(
    "state, valid_expected",
    [
        # Empty: only right actions (left would duplicate them); EOS below min length
        ([0, 0, 0, 0, 0], {(1, 1), (1, 2), (1, 3), (1, 4)}),
        # Partial: everything valid
        ([1, 2, 0, 0, 0], {(1, 1), (1, 2), (1, 3), (1, 4),
                           (0, 1), (0, 2), (0, 3), (0, 4), EOS}),
        # Full: only EOS
        ([1, 2, 2, 1, 1], {EOS}),
    ],
)
def test__get_mask_invalid_actions_forward__returns_expected(env, state, valid_expected):
    mask = env.get_mask_invalid_actions_forward(tlong(state, device="cpu"), False)
    valid = {a for a, m in zip(env.action_space, mask) if not m}
    assert valid == valid_expected


@pytest.mark.parametrize(
    "state, parents_expected, actions_expected",
    [
        ([0, 0, 0, 0, 0], [], []),
        ([2, 0, 0, 0, 0], [[0, 0, 0, 0, 0]], [(1, 2)]),
        ([1, 2, 3, 0, 0], [[1, 2, 0, 0, 0], [2, 3, 0, 0, 0]], [(1, 3), (0, 1)]),
        ([1, 2, 3, 4, 1], [[1, 2, 3, 4, 0], [2, 3, 4, 1, 0]], [(1, 1), (0, 1)]),
        # Same parent from both ends, through two different actions
        ([1, 1, 0, 0, 0], [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], [(1, 1), (0, 1)]),
    ],
)
def test__get_parents__returns_expected(env, state, parents_expected, actions_expected):
    parents, actions = env.get_parents(tlong(state, device="cpu"), False)
    assert len(parents) == len(parents_expected)
    for p, p_e in zip(parents, parents_expected):
        assert torch.equal(p, tlong(p_e, device="cpu"))
    assert actions == actions_expected


@pytest.mark.parametrize(
    "state, action, next_state",
    [
        ([0, 0, 0, 0, 0], (1, 1), [1, 0, 0, 0, 0]),
        ([1, 0, 0, 0, 0], (1, 2), [1, 2, 0, 0, 0]),
        # Left: shift right and write at position 0
        ([1, 2, 0, 0, 0], (0, 3), [3, 1, 2, 0, 0]),
        ([3, 1, 2, 0, 0], (0, 4), [4, 3, 1, 2, 0]),
        ([4, 3, 1, 2, 0], (0, 2), [2, 4, 3, 1, 2]),
        # EOS leaves the state unchanged
        ([2, 4, 3, 1, 2], EOS, [2, 4, 3, 1, 2]),
    ],
)
def test__step__returns_expected(env, state, action, next_state):
    env.set_state(tlong(state, device="cpu"))
    _, _, valid = env.step(action)
    assert valid
    assert torch.equal(env.state, tlong(next_state, device="cpu"))


def test__step__left_action_from_empty_is_invalid(env):
    _, _, valid = env.step((0, 1))
    assert not valid
    assert env.equal(env.state, env.source)


def test__step_backwards__undoes_both_sides(env):
    state = tlong([1, 2, 3, 0, 0], device="cpu")
    env.set_state(state.clone())
    env.step_backwards((0, 1))
    assert torch.equal(env.state, tlong([2, 3, 0, 0, 0], device="cpu"))
    env.set_state(state.clone())
    env.step_backwards((1, 3))
    assert torch.equal(env.state, tlong([1, 2, 0, 0, 0], device="cpu"))


def test__number_of_build_orders(env, env_append):
    # Bidirectional: 2**(n-1) orders (each token after the first goes left or right).
    # Append-only: exactly one.
    for state in ([1, 0, 0, 0, 0], [1, 2, 0, 0, 0], [1, 1, 1, 0, 0], [2, 1, 4, 2, 3]):
        state = tlong(state, device="cpu")
        n = int(env._get_seq_length(state))
        assert len(env.get_trajectories([], [], [state], [])[0]) == 2 ** (n - 1)
        assert len(env_append.get_trajectories([], [], [state], [])[0]) == 1


def test__states2proxy__same_as_dna():
    # The TF8 proxy must receive exactly what it received from the DNA environment
    tf8 = TF8Sequence(min_length=8, max_length=8, device="cpu")
    dna = DNA(min_length=8, max_length=8, device="cpu")
    states = tf8.get_uniform_terminating_states(200, seed=0)
    assert np.array_equal(np.asarray(tf8.states2proxy(states)),
                          np.asarray(dna.states2proxy(states)))


class TestTF8Bidirectional(common.BaseTestsDiscrete):
    """Common tests for discrete environments, bidirectional mode."""

    @pytest.fixture(autouse=True)
    def setup(self, env):
        self.env = env
        self.repeats = {}
        self.n_states = {}
        self.batch_size = {}


class TestTF8AppendOnly(common.BaseTestsDiscrete):
    """Common tests for discrete environments, append-only mode."""

    @pytest.fixture(autouse=True)
    def setup(self, env_append):
        self.env = env_append
        self.repeats = {}
        self.n_states = {}
        self.batch_size = {}
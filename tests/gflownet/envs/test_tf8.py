import common
import pytest
import torch

from gflownet.envs.sequences.base import BACK, FRONT, SequenceBase
from gflownet.utils.common import tlong


@pytest.fixture
def env():
    return SequenceBase(min_length=1, max_length=5, bidirectional=True, device="cpu")


@pytest.fixture
def env_default():
    return SequenceBase(min_length=1, max_length=5, device="cpu")


def test__bidirectional_is_off_by_default(env_default):
    assert env_default.bidirectional is False
    assert env_default.action_space == [(1,), (2,), (-1,)]
    assert env_default.eos == (-1,)


def test__get_action_space__returns_expected(env):
    assert env.action_space == [(1, BACK), (2, BACK), (1, FRONT), (2, FRONT), (-1, BACK)]
    assert env.eos == (-1, BACK)


@pytest.mark.parametrize(
    "state, mask_expected",
    [
        # Empty: only back actions (front would duplicate them); EOS below min length
        ([0, 0, 0, 0, 0], [False, False, True, True, True]),
        # Partial: everything valid
        ([1, 2, 0, 0, 0], [False, False, False, False, False]),
        # Full: only EOS
        ([1, 2, 2, 1, 1], [True, True, True, True, False]),
    ],
)
def test__get_mask_invalid_actions_forward__returns_expected(env, state, mask_expected):
    state = tlong(state, device=env.device)
    assert env.get_mask_invalid_actions_forward(state, False) == mask_expected


@pytest.mark.parametrize(
    "state, parents_expected, parents_a_expected",
    [
        ([0, 0, 0, 0, 0], [], []),
        ([2, 0, 0, 0, 0], [[0, 0, 0, 0, 0]], [(2, BACK)]),
        (
            [1, 2, 2, 0, 0],
            [[1, 2, 0, 0, 0], [2, 2, 0, 0, 0]],
            [(2, BACK), (1, FRONT)],
        ),
        (
            [1, 2, 2, 1, 1],
            [[1, 2, 2, 1, 0], [2, 2, 1, 1, 0]],
            [(1, BACK), (1, FRONT)],
        ),
    ],
)
def test__get_parents__returns_expected(env, state, parents_expected, parents_a_expected):
    state = tlong(state, device=env.device)
    parents, parents_a = env.get_parents(state, False)
    assert len(parents) == len(parents_expected)
    for p, p_e in zip(parents, parents_expected):
        assert torch.equal(p, tlong(p_e, device=env.device))
    assert parents_a == parents_a_expected


@pytest.mark.parametrize(
    "state, action, next_state",
    [
        ([0, 0, 0, 0, 0], (1, BACK), [1, 0, 0, 0, 0]),
        ([1, 0, 0, 0, 0], (2, BACK), [1, 2, 0, 0, 0]),
        # Front: shift right and write at position 0
        ([1, 2, 0, 0, 0], (2, FRONT), [2, 1, 2, 0, 0]),
        ([2, 1, 2, 0, 0], (1, FRONT), [1, 2, 1, 2, 0]),
        # Front into the last free slot
        ([1, 2, 1, 2, 0], (2, FRONT), [2, 1, 2, 1, 2]),
        # EOS leaves the state unchanged
        ([2, 1, 2, 1, 2], (-1, BACK), [2, 1, 2, 1, 2]),
    ],
)
def test__step__returns_expected(env, state, action, next_state):
    env.set_state(tlong(state, device=env.device))
    _, _, valid = env.step(action)
    assert valid
    assert torch.equal(env.state, tlong(next_state, device=env.device))


def test__step__front_action_from_empty_is_invalid(env):
    _, _, valid = env.step((1, FRONT))
    assert not valid
    assert env.equal(env.state, env.source)


def test__get_mask_invalid_actions_backward__matches_parents(env):
    state = tlong([1, 2, 2, 0, 0], device=env.device)
    mask = env.get_mask_invalid_actions_backward(state, False)
    valid = [a for a, m in zip(env.action_space, mask) if not m]
    assert set(valid) == {(2, BACK), (1, FRONT)}


def test__step_backwards__undoes_both_sides(env):
    state = tlong([1, 2, 2, 0, 0], device=env.device)
    env.set_state(state)
    env.step_backwards((1, FRONT))
    assert torch.equal(env.state, tlong([2, 2, 0, 0, 0], device=env.device))
    env.set_state(state)
    env.step_backwards((2, BACK))
    assert torch.equal(env.state, tlong([1, 2, 0, 0, 0], device=env.device))


def test__every_sequence_has_2_to_the_n_minus_1_build_orders(env):
    for state in ([1, 0, 0, 0, 0], [1, 2, 0, 0, 0], [1, 2, 2, 0, 0], [2, 1, 1, 2, 1]):
        state = tlong(state, device=env.device)
        trajs, _ = env.get_trajectories([], [], [state], [])
        n = int(env._get_seq_length(state))
        assert len(trajs) == 2 ** (n - 1)


class TestSequenceBidirectional(common.BaseTestsDiscrete):
    @pytest.fixture(autouse=True)
    def setup(self, env):
        self.env = env
        self.repeats = {
            "test__reset__state_is_source": 10,
            "test__forward_actions_have_nonzero_backward_prob": 10,
            "test__backward_actions_have_nonzero_forward_prob": 10,
            "test__trajectories_are_reversible": 10,
            "test__step_random__does_not_sample_invalid_actions_forward": 10,
            "test__step_random__does_not_sample_invalid_actions_backward": 10,
            "test__sample_actions__get_logprobs__return_valid_actions_and_logprobs": 10,
            "test__get_parents_step_get_mask__are_compatible": 10,
            "test__state2readable__is_reversible": 10,
        }
        self.n_states = {
            "test__get_logprobs__all_finite_in_random_forward_transitions": 10,
            "test__get_logprobs__all_finite_in_random_backward_transitions": 10,
        }
        self.batch_size = {
            "test__sample_actions__get_logprobs__batched_forward_trajectories": 10,
            "test__sample_actions__get_logprobs__batched_backward_trajectories": 10,
            "test__get_logprobs__all_finite_in_accumulated_forward_trajectories": 10,
        }
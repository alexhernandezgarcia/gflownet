from collections import Counter

import numpy as np
import pytest
import torch

from gflownet.envs.grid import Grid


@pytest.fixture
def grid():
    return Grid()


@pytest.fixture
def grid5x5():
    return Grid(n_dim=2, length=5)


@pytest.fixture
def grid10x10x10():
    return Grid(n_dim=3, length=10)


def test__ensure_equal_length__validates_all_provided_sequences(grid):
    grid._ensure_equal_length([1, 2], states=[3, 4], dones=None)
    grid._ensure_equal_length()
    with pytest.raises(ValueError, match="Length mismatch"):
        grid._ensure_equal_length([1, 2], arg0=[1])


@pytest.mark.parametrize("backward", [False, True])
def test__get_masks_batch__matches_single_state_masks(grid, backward):
    envs = [Grid(), Grid(length=5), Grid()]
    states = [[0, 0], [1, 2], [2, 2]]
    dones = [False, False, True]
    assert grid.get_masks_batch(envs, states, dones, backward) == [
        env.get_mask(state, done, backward)
        for env, state, done in zip(envs, states, dones)
    ]
    assert grid.get_masks_batch([], [], [], backward) == []
    with pytest.raises(ValueError):
        grid.get_masks_batch(envs, states, dones[:-1], backward)
    with pytest.raises(ValueError):
        grid.get_masks_batch(envs[:-1], states, dones, backward)


@pytest.mark.parametrize("backward", [False, True])
def test__get_valid_actions_batch__matches_single_state_actions(grid, backward):
    envs = [Grid(), Grid(length=5)]
    states = [[0, 0], [1, 2]]
    dones = [False, True]
    masks = grid.get_masks_batch(envs, states, dones, backward)
    assert grid.get_valid_actions_batch(envs, masks, states, dones, backward) == [
        env.get_valid_actions(mask, state, done, backward)
        for env, mask, state, done in zip(envs, masks, states, dones)
    ]
    assert grid.get_valid_actions_batch(envs, states=states, backward=backward) == [
        env.get_valid_actions(state=state, backward=backward)
        for env, state in zip(envs, states)
    ]
    assert grid.get_valid_actions_batch(envs, masks=masks) == [
        env.get_valid_actions(mask=mask) for env, mask in zip(envs, masks)
    ]
    assert grid.get_valid_actions_batch([]) == []
    assert grid.get_valid_actions_batch(envs, backward=backward) == [
        env.get_valid_actions(backward=backward) for env in envs
    ]
    with pytest.raises(ValueError):
        grid.get_valid_actions_batch(envs, masks=masks, states=states, dones=[False])
    with pytest.raises(ValueError):
        grid.get_valid_actions_batch(envs[:-1], masks=masks)


def test__batch_masks_and_actions__use_each_environment_configuration(grid):
    envs = [Grid(length=3), Grid(length=5)]
    states = [[2, 0], [2, 0]]
    dones = [False, False]
    masks = grid.get_masks_batch(envs, states, dones)
    action = (1, 0)

    assert masks[0][envs[0].action2index(action)]
    assert not masks[1][envs[1].action2index(action)]
    actions = grid.get_valid_actions_batch(envs, states=states, dones=dones)
    assert action not in actions[0]
    assert action in actions[1]


def test__get_valid_actions_batch__uses_each_environment_current_state(grid):
    envs = [Grid(), Grid()]
    envs[0].set_state([2, 0])
    envs[1].set_state([0, 2], done=True)
    assert grid.get_valid_actions_batch(envs) == [
        env.get_valid_actions() for env in envs
    ]


def test__step_batch__steps_independent_environments(grid):
    envs = [Grid(), Grid(), Grid(), Grid()]
    envs[2].set_state([2, 0])
    envs[3].set_state([0, 0], done=True)
    actions = [(1, 0), (0, 1), (1, 0), (1, 0)]

    assert grid.step_batch([], []) == []
    assert grid.step_batch(envs, actions) == [
        ([1, 0], (1, 0), True),
        ([0, 1], (0, 1), True),
        ([2, 0], (1, 0), False),
        ([0, 0], (1, 0), False),
    ]
    assert [env.state for env in envs] == [[1, 0], [0, 1], [2, 0], [0, 0]]
    assert grid.state == [0, 0]


def test__step_batch__rejects_mismatched_lengths_before_stepping(grid):
    env = Grid()
    with pytest.raises(ValueError, match="Length mismatch"):
        grid.step_batch([env], [(1, 0), (0, 1)])
    assert env.state == [0, 0]


def test__step_batch__preserves_returned_states(grid, monkeypatch):
    env = Grid()
    state = [0]

    def step(action, skip_mask_check):
        state[0] += action[0]
        return state, action, skip_mask_check

    monkeypatch.setattr(env, "step", step)
    results = grid.step_batch([env], [(1,)], skip_mask_check=True)
    state[0] += 1
    assert results == [([1], (1,), True)]


def test__step_backwards_batch__steps_independent_environments(grid):
    envs = [Grid(), Grid(), Grid(), Grid()]
    envs[0].set_state([1, 1])
    envs[1].set_state([1, 1])
    envs[3].set_state([1, 1], done=True)
    actions = [(1, 0), (0, 1), (1, 0), envs[3].eos]

    assert grid.step_backwards_batch([], []) == []
    assert grid.step_backwards_batch(envs, actions) == [
        ([0, 1], (1, 0), True),
        ([1, 0], (0, 1), True),
        ([0, 0], (1, 0), False),
        ([1, 1], envs[3].eos, True),
    ]
    assert [env.state for env in envs] == [[0, 1], [1, 0], [0, 0], [1, 1]]
    assert not envs[3].done
    assert grid.state == [0, 0]


def test__step_backwards_batch__rejects_mismatched_lengths_before_stepping(grid):
    env = Grid()
    env.set_state([1, 1])
    with pytest.raises(ValueError, match="Length mismatch"):
        grid.step_backwards_batch([env], [(1, 0), (0, 1)])
    assert env.state == [1, 1]


def test__step_backwards_batch__preserves_returned_states(grid, monkeypatch):
    env = Grid()
    state = [0]

    def step(action, skip_mask_check):
        state[0] += action[0]
        return state, action, skip_mask_check

    monkeypatch.setattr(env, "step_backwards", step)
    results = grid.step_backwards_batch([env], [(1,)], skip_mask_check=True)
    state[0] += 1
    assert results == [([1], (1,), True)]


@pytest.mark.parametrize(
    "state_x, state_y, is_equal",
    [
        ### Integers
        (
            0,
            0,
            True,
        ),
        (
            17,
            17,
            True,
        ),
        (
            17,
            18,
            False,
        ),
        ### Floats
        (
            0.0,
            0.0,
            True,
        ),
        (
            17.8,
            17.8,
            True,
        ),
        (
            17.0,
            18.0,
            False,
        ),
        (
            17.0,
            18.0,
            False,
        ),
        ### Lists
        (
            [],
            [],
            True,
        ),
        (
            [],
            [0],
            False,
        ),
        (
            [0],
            [0],
            True,
        ),
        (
            [0],
            [1],
            False,
        ),
        (
            [0, 1, -1],
            [0, 1, -1],
            True,
        ),
        (
            [0, 1, 1],
            [0, 1, -1],
            False,
        ),
        (
            [0, 1],
            [0, 1, -1],
            False,
        ),
        (
            [0.0, 1.0, -1.0],
            [0.0, 1.0, -1.0],
            True,
        ),
        (
            [0.0, 1.0, -1.0],
            [0.0, 1.0, 1.0],
            False,
        ),
        (
            ["a", "b", -1, 1],
            ["a", "b", -1, 1],
            True,
        ),
        (
            ["a", "b", -1, 0],
            ["a", "b", -1, 1],
            False,
        ),
        ### Lists of lists
        (
            [[0, 1], ["a", "b", -1, 0]],
            [[0, 1], ["a", "b", -1, 0]],
            True,
        ),
        (
            [[0, 1], ["a", "b", -1, 1]],
            [[0, 1], ["a", "b", -1, 0]],
            False,
        ),
        (
            [[0, 1], ["a", "b", -1, 0], 0.5],
            [[0, 1], ["a", "b", -1, 0], 0.5],
            True,
        ),
        (
            [[0, 1], ["a", "b", -1, 0], 0.5],
            [[0, 1], ["a", "b", -1, 0], 1.5],
            False,
        ),
        ### Tensors
        (
            torch.tensor([0.0, 1.0, -1.0]),
            torch.tensor([0.0, 1.0, -1.0]),
            True,
        ),
        (
            torch.tensor([0.0, 1.0, -1.0]),
            torch.tensor([0.0, 1.0, 1.0]),
            False,
        ),
        (
            torch.tensor([0.0, 1.0, -1.0, torch.nan]),
            torch.tensor([0.0, 1.0, -1.0, torch.nan]),
            True,
        ),
        (
            torch.tensor([0.0, 1.0, -1.0, torch.nan]),
            torch.tensor([0.0, 1.0, 1.0, torch.nan]),
            False,
        ),
        (
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            True,
        ),
        (
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.00001]]),
            False,
        ),
        ### Numpy
        (
            np.array([0.0, 1.0, -1.0]),
            np.array([0.0, 1.0, -1.0]),
            True,
        ),
        (
            np.array([0.0, 1.0, -1.0]),
            np.array([0.0, 1.0, 1.0]),
            False,
        ),
        (
            np.array([0.0, 1.0, -1.0, np.nan]),
            np.array([0.0, 1.0, -1.0, np.nan]),
            True,
        ),
        (
            np.array([0.0, 1.0, -1.0, np.nan]),
            np.array([0.0, 1.0, 1.0, np.nan]),
            False,
        ),
        (
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            True,
        ),
        (
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.00001]]),
            False,
        ),
        ### Dictionaries
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 1: ["a", "b"]},
            True,
        ),
        # Key is different
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 2: ["a", "b"]},
            False,
        ),
        # Value is different
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 1: ["a", "c"]},
            False,
        ),
        # Order of keys are different
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {1: ["a", "b"], 0: [1, 2, 3]},
            True,
        ),
        # Different lengths
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 1: ["a", "b"], 2: 0},
            False,
        ),
        (
            {0: [1, 2, 3], 1: ["a", "b"], 2: 0},
            {0: [1, 2, 3], 1: ["a", "b"]},
            False,
        ),
        ### Counters
        (
            Counter(),
            Counter(),
            True,
        ),
        (
            Counter({1: 1}),
            Counter({1: 1}),
            True,
        ),
        (
            Counter({1: 1}),
            Counter({1: 2}),
            False,
        ),
        (
            Counter({1: 1}),
            Counter({2: 1}),
            False,
        ),
        (
            Counter({1: 1}),
            Counter(),
            False,
        ),
        ### Tuples
        (
            (),
            (),
            True,
        ),
        (
            (1,),
            (1,),
            True,
        ),
        (
            (1,),
            (2,),
            False,
        ),
        (
            (1, 2),
            (1, 2, 3),
            False,
        ),
        (
            (1, [0, 1], "a", (2, 3)),
            (1, [0, 1], "a", (2, 3)),
            True,
        ),
        (
            (1, [0, 1], "a", (2, 3)),
            (1, [0, 1], "b", (2, 3)),
            False,
        ),
        (
            (1, [0, 1], "a", (2, 3)),
            (1, [0, 1], "a", (2, 3, 1)),
            False,
        ),
        ### List of Counter and tuple
        (
            [Counter(), ()],
            [Counter(), ()],
            True,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter({(1, 1): 2}), ()],
            True,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter({(1, 1): 3}), ()],
            False,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter({(1, 1): 2}), (1, 2)],
            False,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter(), ()],
            False,
        ),
    ],
)
def test__equal__behaves_as_expected(grid, state_x, state_y, is_equal):
    # The grid is use as a generic environment. Note that the values compared are not
    # grid states, but it does not matter for the purposes of this test.
    env = grid
    assert env.equal(state_x, state_y) == is_equal


@pytest.mark.parametrize(
    "state_x, state_y, rtol, atol, is_close",
    [
        ### Integers
        (
            0,
            0,
            1e-5,
            1e-3,
            True,
        ),
        (
            17,
            17,
            1e-5,
            1e-3,
            True,
        ),
        (
            17,
            18,
            1e-5,
            1e-3,
            False,
        ),
        (
            17,
            18,
            1e-5,
            1,
            True,
        ),
        ### Floats
        (
            0.0,
            0.0,
            1e-5,
            1e-3,
            True,
        ),
        (
            0.002,
            0.001,
            1e-5,
            1e-3,
            True,
        ),
        (
            0.00002,
            0.0000199,
            1e-5,
            1e-3,
            True,
        ),
        (
            0.00002,
            0.0000199,
            1e-5,
            1e-8,
            False,
        ),
        (
            0.002,
            0.001,
            1e-5,
            1e-5,
            False,
        ),
        (
            10000000,
            10000100,
            1e-5,
            1e-5,
            True,
        ),
        (
            17.8,
            17.8,
            1e-5,
            1e-3,
            True,
        ),
        (
            17.0,
            18.0,
            1e-5,
            1e-3,
            False,
        ),
        ### Lists
        (
            [],
            [],
            1e-5,
            1e-3,
            True,
        ),
        (
            [],
            [0],
            1e-5,
            1e-3,
            False,
        ),
        (
            [0],
            [0],
            1e-5,
            1e-3,
            True,
        ),
        (
            [0.24],
            [0.25],
            1e-5,
            1e-3,
            False,
        ),
        (
            [0],
            [1],
            1e-5,
            1e-3,
            False,
        ),
        (
            [0, 1, -1],
            [0, 1, -1],
            1e-5,
            1e-3,
            True,
        ),
        (
            [0, 1, 1],
            [0, 1, 1.01],
            1e-5,
            1e-3,
            False,
        ),
        (
            [0, 1],
            [0, 1, -1],
            1e-5,
            1e-3,
            False,
        ),
        (
            [0.0, 1.0, -1.0],
            [0.0, 1.0, -1.0],
            1e-5,
            1e-3,
            True,
        ),
        (
            [0.01, 1.0, 1.0],
            [0.02, 1.0, 1.0],
            1e-5,
            1e-3,
            False,
        ),
        (
            ["a", "b", -1, 1],
            ["a", "b", -1, 1],
            1e-5,
            1e-3,
            True,
        ),
        (
            ["a", "b", -1, 1],
            ["a", "c", -1, 1],
            1e-5,
            1e-3,
            False,
        ),
        (
            ["a", "b", -1, 0.01],
            ["a", "b", -1, 0.02],
            1e-5,
            1e-3,
            False,
        ),
        ### Lists of lists
        (
            [[0, 1], ["a", "b", -1, 0]],
            [[0, 1], ["a", "b", -1, 0]],
            1e-5,
            1e-3,
            True,
        ),
        (
            [[0, 1], ["a", "b", -1, 0.01]],
            [[0, 1], ["a", "b", -1, 0.02]],
            1e-5,
            1e-3,
            False,
        ),
        (
            [[0, 1], ["a", "b", -1, 0.000001]],
            [[0, 1], ["a", "b", -1, 0.000002]],
            1e-5,
            1e-3,
            True,
        ),
        (
            [[0, 1], ["a", "b", -1, 0], 0.50000001],
            [[0, 1], ["a", "b", -1, 0], 0.50000002],
            1e-5,
            1e-3,
            True,
        ),
        (
            [[0, 1], ["a", "b", -1, 0], 0.50000001],
            [[0, 1], ["a", "c", -1, 0], 0.50000002],
            1e-5,
            1e-3,
            False,
        ),
        (
            [[0, 1], ["a", "b", -1, 0], 1.51],
            [[0, 1], ["a", "b", -1, 0], 1.52],
            1e-5,
            1e-3,
            False,
        ),
        ### Tensors
        (
            torch.tensor([0.0, 1.0, -1.0]),
            torch.tensor([0.0, 1.0, -1.0]),
            1e-5,
            1e-3,
            True,
        ),
        (
            torch.tensor([0.0, 1.0, -1.00001]),
            torch.tensor([0.0, 1.0, -1.00002]),
            1e-5,
            1e-3,
            True,
        ),
        (
            torch.tensor([0.0, 1.0, 1.01]),
            torch.tensor([0.0, 1.0, 1.02]),
            1e-5,
            1e-3,
            False,
        ),
        (
            torch.tensor([0.0, 1.0, -1.0, torch.nan]),
            torch.tensor([0.0, 1.0, -1.0, torch.nan]),
            1e-5,
            1e-3,
            True,
        ),
        (
            torch.tensor([0.0, 1.0, 1.01, torch.nan]),
            torch.tensor([0.0, 1.0, 1.02, torch.nan]),
            1e-5,
            1e-3,
            False,
        ),
        (
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            1e-5,
            1e-3,
            True,
        ),
        (
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.00001]]),
            1e-5,
            1e-3,
            True,
        ),
        (
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.01]]),
            torch.tensor([[0.0, 1.0, -1.0], [1.0, 2.0, -1.02]]),
            1e-5,
            1e-3,
            False,
        ),
        ### Numpy
        (
            np.array([0.0, 1.0, -1.0]),
            np.array([0.0, 1.0, -1.0]),
            1e-5,
            1e-3,
            True,
        ),
        (
            np.array([0.0, 1.0, -1.000001]),
            np.array([0.0, 1.0, -1.000002]),
            1e-5,
            1e-3,
            True,
        ),
        (
            np.array([0.01, 1.0, 1.0]),
            np.array([0.02, 1.0, 1.0]),
            1e-5,
            1e-3,
            False,
        ),
        (
            np.array([0.0, 1.0, -1.0, np.nan]),
            np.array([0.0, 1.0, -1.0, np.nan]),
            1e-5,
            1e-3,
            True,
        ),
        (
            np.array([0.0, 1.05, 1.0, np.nan]),
            np.array([0.0, 1.06, 1.0, np.nan]),
            1e-5,
            1e-3,
            False,
        ),
        (
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            1e-5,
            1e-3,
            True,
        ),
        (
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.0]]),
            np.array([[0.0, 1.0, -1.0], [1.0, 2.0, -1.00001]]),
            1e-5,
            1e-3,
            True,
        ),
        ### Dictionaries
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 1: ["a", "b"]},
            1e-5,
            1e-3,
            True,
        ),
        (
            {0: [1, 2, 3.00001], 1: ["a", "b"]},
            {0: [1, 2, 3.00002], 1: ["a", "b"]},
            1e-5,
            1e-3,
            True,
        ),
        # Key is different
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 2: ["a", "b"]},
            1e-5,
            1e-3,
            False,
        ),
        # Value is different
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 1: ["a", "c"]},
            1e-5,
            1e-3,
            False,
        ),
        (
            {0: [1, 2, 3.02], 1: ["a", "b"]},
            {0: [1, 2, 3.01], 1: ["a", "b"]},
            1e-5,
            1e-3,
            False,
        ),
        # Order of keys are different
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {1: ["a", "b"], 0: [1, 2, 3]},
            1e-5,
            1e-3,
            True,
        ),
        (
            {0: [1, 2.0001, 3], 1: ["a", "b"]},
            {1: ["a", "b"], 0: [1, 2.0002, 3]},
            1e-5,
            1e-3,
            True,
        ),
        # Different lengths
        (
            {0: [1, 2, 3], 1: ["a", "b"]},
            {0: [1, 2, 3], 1: ["a", "b"], 2: 0},
            1e-5,
            1e-3,
            False,
        ),
        (
            {0: [1, 2, 3], 1: ["a", "b"], 2: 0},
            {0: [1, 2, 3], 1: ["a", "b"]},
            1e-5,
            1e-3,
            False,
        ),
        ### Counters
        (
            Counter(),
            Counter(),
            1e-5,
            1e-3,
            True,
        ),
        (
            Counter({1: 1}),
            Counter({1: 1}),
            1e-5,
            1e-3,
            True,
        ),
        (
            Counter({1: 1.00009}),
            Counter({1: 1.0001}),
            1e-5,
            1e-3,
            True,
        ),
        (
            Counter({1: 1}),
            Counter({1: 0.9}),
            1e-5,
            1e-3,
            False,
        ),
        (
            Counter({1: 1}),
            Counter({2: 1}),
            1e-5,
            1e-3,
            False,
        ),
        (
            Counter({1: 1}),
            Counter(),
            1e-5,
            1e-3,
            False,
        ),
        ### Tuples
        (
            (),
            (),
            1e-5,
            1e-3,
            True,
        ),
        (
            (1,),
            (1,),
            1e-5,
            1e-3,
            True,
        ),
        (
            (0.99999,),
            (1,),
            1e-5,
            1e-3,
            True,
        ),
        (
            (1,),
            (0.9,),
            1e-5,
            1e-3,
            False,
        ),
        (
            (1, 2),
            (1, 2, 3),
            1e-5,
            1e-3,
            False,
        ),
        (
            (1, [0, 1], "a", (2, 3)),
            (1, [0, 1], "a", (2, 3)),
            1e-5,
            1e-3,
            True,
        ),
        (
            (1, [0, 1], "a", (2, 3)),
            (1, [0, 1], "b", (2, 3)),
            1e-5,
            1e-3,
            False,
        ),
        (
            (1, [0, 1], "a", (2, 3)),
            (1, [0, 1], "a", (2, 3, 1)),
            1e-5,
            1e-3,
            False,
        ),
        ### List of Counter and tuple
        (
            [Counter(), ()],
            [Counter(), ()],
            1e-5,
            1e-3,
            True,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter({(1, 1): 2}), ()],
            1e-5,
            1e-3,
            True,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter({(1, 1): 2.1}), ()],
            1e-5,
            1e-3,
            False,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter({(1, 1): 2}), (1, 2)],
            1e-5,
            1e-3,
            False,
        ),
        (
            [Counter({(1, 1): 2}), ()],
            [Counter(), ()],
            1e-5,
            1e-3,
            False,
        ),
    ],
)
def test__isclose__behaves_as_expected(grid, state_x, state_y, rtol, atol, is_close):
    # The grid is use as a generic environment. Note that the values compared are not
    # grid states, but it does not matter for the purposes of this test.
    env = grid
    assert env.isclose(state_x, state_y, rtol=rtol, atol=atol) == is_close


@pytest.mark.parametrize(
    "env, n_states, max_attempts",
    [
        ("grid5x5", 10, 5),
        ("grid10x10x10", 20, 19),
    ],
)
def test__get_random_states__raises_value_error_if_n_states_larger_than_max_attempts(
    env, n_states, max_attempts, request
):
    env = request.getfixturevalue(env)
    with pytest.raises(ValueError):
        states = env.get_random_states(
            n_states, unique=True, exclude_source=False, max_attempts=max_attempts
        )
        assert True


@pytest.mark.parametrize(
    "env, n_states",
    [
        ("grid", 3),
        ("grid5x5", 10),
        ("grid10x10x10", 20),
    ],
)
def test__get_random_states__returns_unique_states_if_unique_is_true(
    env, n_states, request
):
    env = request.getfixturevalue(env)
    states = env.get_random_states(
        n_states, unique=True, exclude_source=False, max_attempts=10000
    )
    # Check that the number of states is the requested one
    assert len(states) == n_states
    # Check that all states are different
    states_unique = []
    for state in states:
        if not any([env.equal(state, s) for s in states_unique]):
            states_unique.append(state)
    assert len(states_unique) == len(states)


@pytest.mark.parametrize(
    "env, n_states",
    [
        ("grid", 3),
        ("grid5x5", 10),
        ("grid5x5", 20),
        ("grid10x10x10", 20),
    ],
)
def test__get_random_states__does_not_contain_the_source_if_exclude_source_is_true(
    env, n_states, request
):
    env = request.getfixturevalue(env)
    states = env.get_random_states(
        n_states, unique=False, exclude_source=True, max_attempts=10000
    )
    # Check that the number of states is the requested one
    assert len(states) == n_states
    # Check that the source state is not included
    assert all([not env.is_source(state) for state in states])


@pytest.mark.parametrize(
    "env",
    [
        ("grid"),
        ("grid5x5"),
        ("grid10x10x10"),
    ],
)
def test__eq__returns_true_for_copied_envs(env, request):
    env = request.getfixturevalue(env)
    env_copy = env.copy()
    assert env == env_copy
    # Changing id does not make environments not equal
    env.set_id("banana")
    assert env == env_copy


@pytest.mark.parametrize(
    "env",
    [
        ("grid"),
        ("grid5x5"),
        ("grid10x10x10"),
    ],
)
@pytest.mark.parametrize(
    "key, value",
    [
        ("continuous", True),
        ("n_dim", 1),
        ("state", [1]),
        ("eos", (1, 2)),
        ("source", []),
        ("source", {"a": 1, "b": 2}),
        ("state", torch.tensor([0.0, 1.0, -1.0])),
        ("state", np.array([0.0, 1.0, -1.0])),
    ],
)
def test__eq__returns_false_if_attribute_is_changed(env, key, value, request):
    env = request.getfixturevalue(env)
    env_copy = env.copy()
    env.__dict__[key] = value
    assert env != env_copy


@pytest.mark.parametrize(
    "env, subenv",
    [
        ("grid", "grid5x5"),
        ("grid5x5", "grid"),
        ("grid10x10x10", "grid5x5"),
    ],
)
def test__eq__returns_true_for_copied_envs_with_nested_subenv(env, subenv, request):
    env = request.getfixturevalue(env)
    subenv = request.getfixturevalue(subenv)
    env.__dict__["subenv_nested"] = subenv.copy().set_id(0)
    env.__dict__["subenv_nested_list"] = [
        subenv.copy().set_id(1),
        subenv.copy().set_id(2),
    ]
    env.__dict__["subenv_nested_dict"] = {
        11: subenv.copy().set_id(11),
        22: subenv.copy().set_id(22),
    }
    env_copy = env.copy()
    assert env == env_copy


@pytest.mark.parametrize(
    "env, subenv",
    [
        ("grid", "grid5x5"),
        ("grid5x5", "grid"),
        ("grid10x10x10", "grid5x5"),
    ],
)
@pytest.mark.parametrize(
    "key, value",
    [
        ("continuous", True),
        ("n_dim", 1),
        ("state", [1]),
        ("eos", (1, 2)),
        ("source", []),
        ("source", {"a": 1, "b": 2}),
        ("state", torch.tensor([0.0, 1.0, -1.0])),
        ("state", np.array([0.0, 1.0, -1.0])),
    ],
)
def test__eq__returns_false_if_attribute_is_changed_in_nested_subenv(
    env, subenv, key, value, request
):
    env = request.getfixturevalue(env)
    subenv = request.getfixturevalue(subenv)
    env.__dict__["subenv_nested"] = subenv
    env_copy = env.copy()
    env.subenv_nested.__dict__[key] = value
    assert env != env_copy


@pytest.mark.parametrize(
    "env, subenv",
    [
        ("grid", "grid5x5"),
        ("grid5x5", "grid"),
        ("grid10x10x10", "grid5x5"),
    ],
)
@pytest.mark.parametrize(
    "key, value",
    [
        ("continuous", True),
        ("n_dim", 1),
        ("state", [1]),
        ("eos", (1, 2)),
        ("source", []),
        ("source", {"a": 1, "b": 2}),
        ("state", torch.tensor([0.0, 1.0, -1.0])),
        ("state", np.array([0.0, 1.0, -1.0])),
    ],
)
def test__eq__returns_false_if_attribute_is_changed_in_nested_subenv_as_list(
    env, subenv, key, value, request
):
    env = request.getfixturevalue(env)
    subenv = request.getfixturevalue(subenv)
    env.__dict__["subenv_nested"] = [subenv.copy().set_id(1), subenv.copy().set_id(2)]
    env_copy = env.copy()
    env.subenv_nested[0].__dict__[key] = value
    assert env != env_copy


@pytest.mark.parametrize(
    "env, subenv",
    [
        ("grid", "grid5x5"),
        ("grid5x5", "grid"),
        ("grid10x10x10", "grid5x5"),
    ],
)
@pytest.mark.parametrize(
    "key, value",
    [
        ("continuous", True),
        ("n_dim", 1),
        ("state", [1]),
        ("eos", (1, 2)),
        ("source", []),
        ("source", {"a": 1, "b": 2}),
        ("state", torch.tensor([0.0, 1.0, -1.0])),
        ("state", np.array([0.0, 1.0, -1.0])),
    ],
)
def test__eq__returns_false_if_attribute_is_changed_in_nested_subenv_as_dict(
    env, subenv, key, value, request
):
    env = request.getfixturevalue(env)
    subenv = request.getfixturevalue(subenv)
    env.__dict__["subenv_nested"] = {
        1: subenv.copy().set_id(1),
        2: subenv.copy().set_id(2),
    }
    env_copy = env.copy()
    env.subenv_nested[1].__dict__[key] = value
    assert env != env_copy

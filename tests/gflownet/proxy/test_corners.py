import pytest
import torch

from gflownet.envs.grid import Grid
from gflownet.proxy.box.corners import Corners


@pytest.mark.parametrize("do_gaussians", [True, False])
def test_count_modes(do_gaussians):
    proxy = Corners(n_dim=2, mu=0.75, sigma=0.05, do_gaussians=do_gaussians)
    proxy.setup()
    states = torch.tensor(
        [
            [0.1, 0.1],
            [-0.1, 0.1],
            [0.7, 0.7],
            [0.7, 0.7],
            [0.75, 0.7],
            [-0.7, 0.7],
            [0.7, -0.7],
            [-0.7, -0.7],
        ]
    )

    assert proxy.count_modes(states[:2]) == (0, 4)
    assert proxy.count_modes(states[:5]) == (1, 4)
    assert proxy.count_modes(states) == (4, 4)


def test_count_modes_uses_gaussian_width():
    proxy = Corners(n_dim=3, mu=0.5, sigma=0.01)
    proxy.setup()
    states = torch.tensor([[0.55, 0.5, 0.5], [-0.58, 0.58, 0.5]])
    assert proxy.count_modes(states) == (1, 8)


def test_count_modes_ignores_ties_between_corners():
    proxy = Corners(n_dim=2, mu=0.25, sigma=0.1)
    proxy.setup()
    states = torch.tensor([[0.0, 0.25], [0.25, 0.0]])
    assert proxy.count_modes(states) == (0, 4)


def test_count_modes_uses_high_score_region():
    proxy = Corners(n_dim=2, do_gaussians=False)
    proxy.setup()
    states = torch.tensor([[0.6, 0.7], [-0.8, 0.7], [0.7, -0.5]])
    assert proxy.count_modes(states) == (1, 4)


@pytest.mark.parametrize("do_gaussians", [True, False])
@pytest.mark.parametrize("length", [3, 20])
def test_count_modes_uses_reachable_grid_peaks(length, do_gaussians):
    grid = Grid(length=length)
    proxy = Corners(mu=0.75, sigma=0.05, do_gaussians=do_gaussians)
    proxy.setup(grid)
    states = grid.states2proxy(grid.get_all_terminating_states())
    scores = proxy(states)

    assert proxy.count_modes(states[scores == scores.max()]) == (4, 4)
    assert proxy.count_modes(states[scores == scores.min()]) == (0, 4)

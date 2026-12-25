"""Tests of make_tied_control.py in scripts/tree/dataset_generators/."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
TREE_DATA = REPO / "tests" / "data" / "tree"
GENERATORS = REPO / "scripts" / "tree" / "dataset_generators"
THRESHOLD_CHECK = (
    REPO / "scripts" / "tree" / "threshold_check" / "threshold_target_check.py"
)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test__tied_control__writes_to_tree_data_folder():
    assert load(GENERATORS / "make_tied_control.py").OUT_ROOT == TREE_DATA


@pytest.mark.parametrize("maker", ["make_tied", "make_control"])
def test__tied_control__deterministic_and_binary(maker):
    module = load(GENERATORS / "make_tied_control.py")
    X1, y1, names = getattr(module, maker)(3, 100)
    X2, y2, _ = getattr(module, maker)(3, 100)
    assert X1.shape == (100, 3) and len(names) == 3
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert set(np.unique(y1)) <= {0, 1}


def test__tied__has_ties_and_control_has_none():
    module = load(GENERATORS / "make_tied_control.py")
    X, _, _ = module.make_tied(0, 100)
    assert set(np.unique(X[:, 0])) <= {0.0, 1.0}
    assert (X[:, 1] == 0).mean() > 0.5
    X, _, _ = module.make_control(0, 100)
    assert all(len(np.unique(X[:, j])) == 100 for j in range(3))


def test__tied_control__used_by_table1_script():
    check = load(THRESHOLD_CHECK)
    assert check.make_tied.__module__ == "make_tied_control"
    assert check.make_control.__module__ == "make_tied_control"


def test__tied_control__main_writes_csvs(tmp_path):
    module = load(GENERATORS / "make_tied_control.py")
    module.main([0, 1], 50, out_root=tmp_path)
    for name, cols in (
        ("tied", ["x_bin", "x_cnt", "x_cont"]),
        ("control", ["x1", "x2", "x3"]),
    ):
        for seed in (0, 1):
            df = pd.read_csv(tmp_path / name / f"{name}_{seed}.csv")
            assert list(df.columns) == cols + ["class", "Split"]
            assert len(df) == 50 and (df["Split"] == "train").all()
            X, y, _ = getattr(module, f"make_{name}")(seed, 50)
            assert np.allclose(df[cols].to_numpy(), X)
            assert np.array_equal(df["class"].to_numpy(), y)

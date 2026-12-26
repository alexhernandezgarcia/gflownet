"""Tests of the synthetic dataset generators in scripts/tree/dataset_generators/."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TREE_DATA = REPO / "tests" / "data" / "tree"
GENERATORS = REPO / "scripts" / "tree" / "dataset_generators"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "script, attr, folder",
    [
        ("prepare_synthetic_cat.py", "OUT_DIR", "synthetic_cat"),
        ("prepare_synthetic_mixed.py", "OUT_DIR", "synthetic_mixed"),
        ("prepare_synthetic_mixed_deep.py", "OUT_DIR", "synthetic_mixed_deep"),
    ],
)
def test__generator__writes_to_its_dataset_folder(script, attr, folder):
    module = load(GENERATORS / script)
    assert getattr(module, attr) == TREE_DATA / folder


@pytest.mark.parametrize(
    "script, attr",
    [
        ("prepare_synthetic_groups.py", "OUT_ROOT"),
        ("make_random_trees.py", "ROOT"),
    ],
)
def test__generator__root_is_tree_data_folder(script, attr):
    module = load(GENERATORS / script)
    assert getattr(module, attr) == TREE_DATA

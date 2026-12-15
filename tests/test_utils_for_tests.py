import pytest
from utils_for_tests import REPO_ROOT, find_root


def test__find_root__returns_repo_root():
    assert find_root() == REPO_ROOT
    assert (REPO_ROOT / "gflownet").is_dir()


def test__find_root__raises_outside_repo(tmp_path):
    with pytest.raises(RuntimeError):
        find_root(start=tmp_path)

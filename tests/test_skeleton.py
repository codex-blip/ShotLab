import importlib
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["data", "features", "scratch", "models", "evaluation", "explain", "api"]


@pytest.mark.parametrize("name", PACKAGES)
def test_every_subpackage_imports(name):
    assert importlib.import_module(f"shotlab.{name}").__doc__


@pytest.mark.parametrize("path", ["data/raw/1.json", "data/shots.parquet"])
def test_raw_data_is_git_ignored(path):
    """The StatsBomb agreement forbids redistributing the data, so git must never pick it up."""
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0


def test_the_data_package_is_not_git_ignored():
    """A bare `data/` ignore rule would also swallow src/shotlab/data/."""
    path = "src/shotlab/data/__init__.py"
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 1

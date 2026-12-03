import shutil
from pathlib import Path

import pytest

from src.config import apply_workdir, load_config
from src.utils import REPO_ROOT


@pytest.fixture(scope="session")
def smoke_cfg_factory():
    def make(workdir):
        return apply_workdir(load_config(smoke=True), workdir)
    return make


@pytest.fixture(scope="session")
def prepared(tmp_path_factory, smoke_cfg_factory):
    """Smoke data prepared once into a temp dir (session scoped)."""
    from src.data.prepare_data import main as prep
    wd = tmp_path_factory.mktemp("work")
    prep(["--smoke-test", "--workdir", str(wd)])
    return wd, smoke_cfg_factory(wd)

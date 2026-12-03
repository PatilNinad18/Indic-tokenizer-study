"""Run the whole smoke pipeline once per tmp dir via the real end-to-end runner."""
import importlib.util
from pathlib import Path

from src.utils import REPO_ROOT

_CACHE = {}


def run_smoke(tmp_path: Path) -> Path:
    wd = tmp_path / "pipeline"
    if str(wd) in _CACHE:
        return wd
    spec = importlib.util.spec_from_file_location("run_all", REPO_ROOT / "scripts" / "run_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc = mod.main(["--smoke-test", "--workdir", str(wd)])
    assert rc == 0
    _CACHE[str(wd)] = True
    return wd

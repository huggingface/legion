import os

import pytest
from harbor.environments.docker.docker import DockerEnvironment

from legion.harbor import envs, resources
from legion.harbor.config import BUILTIN

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


@pytest.fixture
def message_board_provider(monkeypatch):
    original = resources.load_module
    module = original(BUILTIN / "resources" / "message_board.py")
    monkeypatch.setattr(
        resources,
        "load_module",
        lambda path: module if path.name == "message_board.py" else original(path),
    )
    return module.Resource



HARBOR_PROBE = DockerEnvironment._egress_control_kernel_support  # Harbor's, even when patched


def _forget_egress_probe():
    envs._EGRESS_OK.clear()
    HARBOR_PROBE.cache_clear()


@pytest.fixture(autouse=True)
def fresh_egress_probe():
    """No test inherits another's egress probe answer: Harbor's cache and the classes legion
    keeps as passed (legion.harbor.envs.EgressProbe)."""
    _forget_egress_probe()
    yield
    _forget_egress_probe()

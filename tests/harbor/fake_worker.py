"""Harbor faked for a `legion-worker` process: its Trials are test_adapter.py's (the real LegionPi
on a fake environment), container networks are faked at their command, the task download writes
an empty folder whose task.toml reads as Harbor's defaults, and the controller's model check asks
tests/fake_models.py. Its verifiers give
TINY_FAKE_REWARD (default 1). `fake_harbor()` (also the task pin) is what
tests/harbor/site/sitecustomize.py installs in every tiny run process."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # `tests` importable

from harbor.models.task.id import GitTaskId

from legion.harbor import sources
from tests.harbor.test_adapter import install


async def download(task, directory):
    directory.mkdir(parents=True, exist_ok=True)
    task.local_path = directory
    return directory


async def resolve(settings):
    """The task pinned without the Hub: commit a*40 of `selector`."""
    task = GitTaskId(git_url="https://example.com/tasks.git", git_commit_id="a" * 40,
                     path=settings.selector)
    return sources.ResolvedTask(task, "d" * 40, "tasks@1")


async def task_configs(task_ids):
    """The pinned tasks' task.toml without the Hub: ones that set nothing (Harbor's defaults)."""
    # here, not at the top: sitecustomize imports this module while the interpreter starts,
    # and building TaskConfig's validator then panics in pydantic_core
    from harbor.models.task.config import TaskConfig

    return [TaskConfig() for _ in task_ids]


def fake_harbor():
    from legion.controller import inference
    from tests import fake_models

    install(setattr).reward = float(os.environ.get("TINY_FAKE_REWARD", "1"))
    sources.download_task, sources.resolve_task = download, resolve
    sources.task_configs = task_configs
    inference.TRANSPORT = fake_models.transport()  # the controller's GET /models

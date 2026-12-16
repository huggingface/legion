from pathlib import Path

import pytest
import yaml
from harbor.models.registry import DatasetMetadata
from harbor.models.task.id import GitTaskId
from pydantic import ValidationError

from legion.harbor.config import BUILTIN, Config, TaskSettings
from legion.harbor.sources import hub_dataset, resolve_task

EXAMPLES = Path(__file__).parent / "examples"


@pytest.mark.parametrize("repo_id", ["org/tasks", "HuggingFaceSwarms/s3-maze.v1_2"])
def test_task_repo_stores_bare_dataset_id(repo_id):
    task = TaskSettings(repo=repo_id, selector="task")
    url = f"https://huggingface.co/datasets/{repo_id}"
    assert task.repo == repo_id
    assert task.model_dump()["repo"] == repo_id
    assert hub_dataset(url) == repo_id


@pytest.mark.parametrize("repo", [
    "", " ", "tasks", "café/repo", "org/.git", ".org/repo", "org/-repo",
    "org/a..b", "org/a--b", "org/...", "org/repo.git", "org/" + "a" * 97,
    "https://huggingface.co/datasets/org/tasks",
    "https://huggingface.co/datasets/org/tasks.git", "https://huggingface.co/datasets/org/.git",
    "org /repo", "/org/repo", "org/repo/", "../foo", "./foo",
    "org/..", "org/.", "datasets/org/repo", "org/repo/extra", "org/repo?x=1",
    "org/repo#x", "http://huggingface.co/datasets/org/repo",
    "https://example.com/datasets/org/repo", "https://huggingface.co/datasets/org/repo?x=1",
    "https://huggingface.co/datasets/org/repo#x", "https://huggingface.co/datasets/org/repo/extra",
    "https://huggingface.co/datasets/../foo", "https://huggingface.co/datasets/org/repo\n",
])
def test_task_repo_rejects_invalid_values(repo):
    with pytest.raises(ValidationError, match="task.repo must be"):
        TaskSettings(repo=repo, selector="task")


@pytest.mark.parametrize("dataset", ["unversioned", "name@@version"])
def test_explicit_dataset_still_requires_a_version(dataset):
    data = Config.load(EXAMPLES / "pi-hf.yaml").task.model_dump()
    data["dataset"] = dataset
    with pytest.raises(ValidationError, match="name@version"):
        TaskSettings.model_validate(data)


@pytest.mark.parametrize(
    "update",
    [
        {"agents": {"count": 0}},
        {"limits": {"run_timeout_seconds": float("inf")}},
        {"limits": {"agent_timeout_seconds": 0}},
        {"inference": {"base_url": "https://secret@router.huggingface.co/v1"}},
        {"message_board": {"mode": "shared"}},
    ],
)
def test_unsupported_or_unsafe_configuration_is_rejected(update):
    data = Config.load(EXAMPLES / "pi-hf.yaml").model_dump()
    data.update(update)
    with pytest.raises(ValidationError):
        Config.model_validate(data)


def test_config_defaults_and_hf_sandbox_board(tmp_path, monkeypatch):
    example = (EXAMPLES / "mini-swarm.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    spec = Config.load(example)
    # Defaults: Legion's own resources and tools, the board's tools, ./results.
    assert spec.resources_dir == BUILTIN / "resources"
    assert spec.tools_dir == BUILTIN / "tools"
    assert spec.output_dir == tmp_path / "results"
    assert spec.tools == ["message_board.*"]
    assert spec.environment.flavor == "cpu-basic"
    data = yaml.safe_load(example.read_text())
    # An explicit empty list opts out of the board's tools.
    assert Config.model_validate({**data, "tools": []}).tools == []
    # A sandbox can't reach a local board, but needs no board at all.
    assert Config.model_validate({**data, "resources": {}}).tools == []
    with pytest.raises(ValidationError, match="space_id"):
        Config.model_validate({**data, "resources": {"message_board": None}})
    data["environment"] = {"backend": "docker", "flavor": "cpu-basic"}
    with pytest.raises(ValidationError, match="only valid with hf-sandbox"):
        Config.model_validate(data)
    data["environment"] = {"backend": "e2b"}  # also a remote VM
    with pytest.raises(ValidationError, match="e2b can't reach a local board"):
        Config.model_validate({**data, "resources": {"message_board": None}})
    # unless the worker's gateway relays it
    board = {"message_board": {"transport": "gateway"}, "gateway": {}}
    assert Config.model_validate({**data, "resources": board}).tools == ["message_board.*"]


@pytest.mark.parametrize("count", [0, 2])
@pytest.mark.parametrize("dataset", ["terminal-bench-2.1@2.1.0", None])
async def test_selector_must_match_once(monkeypatch, count, dataset):
    from legion.harbor import sources

    task = Config.load(EXAMPLES / "pi-hf.yaml").task
    task.dataset = dataset
    task.selector = "*"

    async def metadata(self, name):
        assert name == (dataset or "")
        return DatasetMetadata(
            name=name,
            task_ids=[
                GitTaskId(
                    git_url=f"https://huggingface.co/datasets/{task.repo}",
                    git_commit_id="a" * 40,
                    path=Path(f"tasks/task{i}"),
                )
                for i in range(count)
            ],
        )

    monkeypatch.setattr(sources.GitRepoRegistryClient, "get_dataset_metadata", metadata)
    with pytest.raises(ValueError, match="exactly one") as e:
        await resolve_task(task)
    assert ("list one selector per agent" in str(e.value)) == (count > 1)


async def test_a_list_selector_gives_each_agent_its_own_task_by_position(monkeypatch):
    """A string glob matching one task is every agent's; a list gives names[k] the task its
    k-th entry matches, in the list's order: one entry per agent, each matching one task."""
    from legion.harbor import sources

    task = Config.load(EXAMPLES / "pi-hf.yaml").task

    async def metadata(self, name):
        return DatasetMetadata(name=name, task_ids=[
            GitTaskId(git_url=f"https://huggingface.co/datasets/{task.repo}", git_commit_id="a" * 40, path=Path(f"tasks/team-s{k}"))
            for k in (1, 2, 10)])

    monkeypatch.setattr(sources.GitRepoRegistryClient, "get_dataset_metadata", metadata)
    names = ["agent-001", "agent-002", "agent-003"]
    task.selector = "team-s1?"
    assert "tasks" not in await sources.pin_tasks(task, names)
    task.selector = ["team-s10", "team-s1", "team-s2*"]
    pinned = await sources.pin_tasks(task, names)
    assert {n: Path(t["path"]).name for n, t in pinned["tasks"].items()} == {
        "agent-001": "team-s10", "agent-002": "team-s1", "agent-003": "team-s2"}
    for selector, agents, error in [
        (["team-s1", "team-s2"], names, "agents.count: 2"),  # one entry per agent
        (["team-s1", "team-s2", "team-s10"], [], "naming: consecutive-id"),  # words or roles
        (["team-s1", "team-s2", "team-s3"], names, "'team-s3' must match exactly one"),
        (["team-s1", "team-s2", "team-s*"], names, "'team-s\\*' must match exactly one"),
        (["team-s1", "team-s2", "team-s2"], names, "each agent needs its own"),
    ]:
        task.selector = selector
        with pytest.raises(ValueError, match=error):
            await sources.pin_tasks(task, agents)
    with pytest.raises(ValueError, match="one task per agent"):
        await resolve_task(task)


async def test_sweep_dataset_discovery_is_shared_across_selectors(monkeypatch):
    from legion import rundir
    from legion.harbor import sources

    task = Config.load(EXAMPLES / "pi-hf.yaml").task
    task.revision = "a" * 40
    calls = []

    async def metadata(self, name):
        calls.append(name)
        return DatasetMetadata(name="sample", version="1", task_ids=[
            GitTaskId(git_url=f"https://huggingface.co/datasets/{task.repo}", git_commit_id="a" * 40, path=Path(f"tasks/task{i}"))
            for i in (1, 2)])

    monkeypatch.setattr(sources.GitRepoRegistryClient, "get_dataset_metadata", metadata)
    token = sources.dataset_cache.set(rundir.InitCache())
    try:
        task.selector = "task1"
        first = await sources.pin_tasks(task, [])
        task.selector = "task2"
        second = await sources.pin_tasks(task, [])
    finally:
        sources.dataset_cache.reset(token)
    assert len(calls) == 1
    assert first["task"]["path"] != second["task"]["path"]


async def test_preserves_registry_and_separate_task_commit(monkeypatch):
    from legion.harbor import sources

    task = Config.load(EXAMPLES / "pi-hf.yaml").task

    async def metadata(self, name):
        assert self._repo.git_url == f"https://huggingface.co/datasets/{task.repo}"
        assert name == task.dataset
        return DatasetMetadata(
            name=name,
            task_ids=[
                GitTaskId(
                    git_url=f"https://huggingface.co/datasets/{task.repo}",
                    git_commit_id="b" * 40,
                    path=Path("tasks/regex-log"),
                )
            ],
        )

    monkeypatch.setattr(sources.GitRepoRegistryClient, "get_dataset_metadata", metadata)
    result = await resolve_task(task)
    assert result.registry_commit == task.revision
    assert result.task_id.git_commit_id == "b" * 40
    assert result.task_id.git_url == f"https://huggingface.co/datasets/{task.repo}"
    assert result.manifest()["dataset"] == task.dataset


async def test_repository_discovery_preserves_identity_and_pinned_task(monkeypatch):
    from legion.harbor import sources

    task = Config.load(EXAMPLES / "pi-hf.yaml").task.model_copy(update={"dataset": None})
    identity = f"huggingface.co/harborframework/terminal-bench-2.1/tree/{task.revision}/tasks"

    async def metadata(self, name):
        assert name == ""
        return DatasetMetadata(
            name=identity,
            version=task.revision[:12],
            task_ids=[
                GitTaskId(
                    git_url=f"https://huggingface.co/datasets/{task.repo}",
                    git_commit_id=task.revision,
                    path=Path("tasks") / name,
                )
                for name in ("another-task", task.selector)
            ],
        )

    monkeypatch.setattr(sources.GitRepoRegistryClient, "get_dataset_metadata", metadata)
    result = await resolve_task(task)
    assert result.registry_commit == task.revision
    assert result.task_id.git_commit_id == task.revision
    assert result.task_id.path == Path("tasks") / task.selector
    assert result.manifest()["dataset"] == f"{identity}@{task.revision[:12]}"


async def test_sweep_dataset_retries_before_creating_shared_cooldown(monkeypatch):
    from legion import hub_retry, rundir
    from legion.harbor import sources

    task = Config.load(EXAMPLES / "pi-hf.yaml").task
    calls = []

    async def fetch(settings):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("temporary")
        return ("commit", "dataset", ["task"])

    monkeypatch.setattr(sources, "_fetch_dataset", fetch)
    monkeypatch.setattr(hub_retry.time, "sleep", lambda delay: None)
    cache = rundir.InitCache()
    token = sources.dataset_cache.set(cache)
    try:
        assert await sources._dataset(task) == ("commit", "dataset", ["task"])
        assert await sources._dataset(task) == ("commit", "dataset", ["task"])
    finally:
        sources.dataset_cache.reset(token)
    assert calls == [1, 1] and not cache.cooldowns

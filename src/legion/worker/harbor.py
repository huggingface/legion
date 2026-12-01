"""What a worker's `harness: harbor` agents share: one `Resources` (the vendored resources; the
board's and world's sockets and proxies run on this host, each agent's Trial is bound to them),
the vendored tool bundle, the task downloaded once, and on hf-sandbox a thread pool sized for
every sandbox call. Prepared at the worker's first Trial start; a failed attempt is retried by
the next one. The worker stops the resources when it exits.

With LEGION_RESULTS_DIR set (a Slurm worker: `<run dir>/results`, on the shared disk), what a run
is graded on outlives the worker's WORK_ROOT (node-local): each ended Trial's `result.json`,
`config.json` and `verifier/` (a multi-step Trial's `steps/<name>/verifier/`) go to
`<dir>/<swarm>/<agent>/trials/<trial>/` (adapters/harbor.py) and the resources' exports, at exit,
to `<dir>/<swarm>/<worker id>/resources/`. Each worker launch also keeps an `IncarnationRecord`
there (and in a local run's `agents/_harbor/`), which legion.results reads.

Each agent is added to the resources as its Trial starts and removed when it leaves (another
worker of the type, a spawned agent and a re-assigned one alike), and the resources' events for
an agent (the board's mentions) go to `emit(agent, event)`, which the worker forwards as the
agent's `resource` event. A resource with a `controller` attribute (resources.spawn) gets
`controller`, the worker's call to the controller as one of its agents (that agent's token).
The gateway (resources.gateway) gets `world` and `board` (resources.world and
resources.message_board, when there are) and `capped`, the worker's check whether an agent's
cost reached its cap; its `usage` events are the agent's usage (worker/main.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import socket
import tempfile
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harbor.utils.env import is_sensitive_env_key, redact_sensitive_value

from legion.harbor.results import write_json
from legion.models import TypeSpec
from legion.secrets_file import exposed, file_secrets, secret_env

log = logging.getLogger(__name__)

RESULTS_ENV = "LEGION_RESULTS_DIR"
# what a Trial is graded on and its ATIF trajectory (Harbor writes agent/trajectory.json when the
# agent phase ends); Harbor 0.25.0 moves a multi-step Trial's files under steps/<name>/
TRIAL_RESULTS = ("result.json", "config.json", "agent/trajectory.json", "verifier",
                 "steps/*/agent/trajectory.json", "steps/*/verifier")
# what `harbor view` shows of a Trial, kept in the agent's synced harness home (the bucket)
TRIAL_VIEW = (*TRIAL_RESULTS, "artifacts", "steps/*/artifacts")
REDACTED = "[redacted]"
MIN_SECRET = 8  # shorter values are not replaced: they would match ordinary text
EXPORT_PUSH_TIMEOUT = 120.0  # s the resources' exports may take to reach the bucket at exit
CHUNK = 1 << 20  # bytes a file is scrubbed in at a time
TMP_SUFFIX = ".legion-tmp"  # a file being written; never synced (adapters/harbor.py)
# Harbor's mask of a secret env value it cannot template (`redact_sensitive_value`: the first 4
# and last 3 characters around ****), as a JSON string
MASKED = re.compile(rb'"[^"\\\s]{0,4}\*{4}[^"\\\s]{0,3}"')
TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")
# attributes of a resource provider (or of Resources) that hold credentials
SECRET_ATTR = re.compile(r"token|secret|key|invite|credential|password", re.IGNORECASE)


def secret_values(*envs: Mapping[str, str], names: Iterable[str] = (),
                  values: Iterable[str] = ()) -> set[str]:
    """What a file that leaves the machine must not contain: in `envs` and the worker's own env,
    the value of every secret-looking name (Harbor's `is_sensitive_env_key`: KEY, SECRET, TOKEN,
    PASSWORD, CREDENTIAL, AUTH) or name in `names`; every value of the worker's secrets file,
    whatever its name (BOARD_INVITE); and `values`. A `${NAME}` value counts as NAME's value."""
    keep, env = set(names), secret_env()
    found = set(file_secrets().values()) | set(values)
    for source in (*envs, env):
        for k, v in source.items():
            if v and (k in keep or is_sensitive_env_key(k)):
                found.add(v)
            for name in TEMPLATE.findall(v or ""):
                found.add(env.get(name, ""))
    return {v for v in found if isinstance(v, str) and len(v) >= MIN_SECRET}


def trial_secrets(trial: Any, values: Iterable[str] = ()) -> set[str]:
    """secret_values() of a Harbor Trial, from the sources Harbor's own Trial._scrub_jobs_dir
    reads and more: the agent's, verifier's and environment's env of its config (the model key
    under whatever name it has), the task's verifier and environment env, the agent's extra env
    and its MCP header secrets. `trial` may be a TrialConfig."""
    config = getattr(trial, "config", trial)
    agent = config.agent
    envs = [agent.env, config.verifier.env, config.environment.env]
    task = getattr(getattr(trial, "task", None), "config", None)
    for part in ("verifier", "environment"):
        envs.append(getattr(getattr(task, part, None), "env", None) or {})
    runner = getattr(trial, "agent", None)
    envs.append(getattr(runner, "extra_env", None) or {})
    extra = set(values)
    with suppress(Exception):  # a Trial (or a fake) without MCP headers, or unresolvable ones
        extra |= set(runner.mcp_header_env.secrets)
    return secret_values(*[e for e in envs if isinstance(e, Mapping)],
                         names=[agent.model_api_key_name] if agent.model_api_key_name else [],
                         values=extra)


def provider_secrets(*objects: Any) -> set[str]:
    """The string values under credential-named attributes of resource providers (a board's
    operator token, invites and agents' credentials, a world's agent tokens, the gateway's
    tokens), nested dicts, lists and sets included."""
    found: set[str] = set()

    def leaves(value: Any, depth: int = 0) -> None:
        if isinstance(value, str):
            found.add(value)
        elif depth < 4 and isinstance(value, Mapping):
            for k, v in value.items():
                leaves(k, depth + 1)
                leaves(v, depth + 1)
        elif depth < 4 and isinstance(value, list | tuple | set | frozenset):
            for v in value:
                leaves(v, depth + 1)

    for obj in objects:
        for name, value in (vars(obj) if hasattr(obj, "__dict__") else {}).items():
            if SECRET_ATTR.search(name):
                leaves(value)
    return {v for v in found if len(v) >= MIN_SECRET}


def secret_forms(secrets: Iterable[str]) -> list[bytes]:
    """Each secret as it can appear in a file: as written; JSON-escaped (ASCII or not, and
    twice, inside a JSON string in JSON); as repr() writes it; URL-encoded; and as Harbor masks
    it. Longest first."""
    forms: set[str] = set()
    for s in secrets:
        once = json.dumps(s)[1:-1]
        forms |= {s, once, json.dumps(s, ensure_ascii=False)[1:-1], json.dumps(once)[1:-1],
                  repr(s)[1:-1], urllib.parse.quote(s, safe=""), redact_sensitive_value(s)}
    return sorted((f.encode() for f in forms if len(f) >= MIN_SECRET and f != "****"),
                  key=len, reverse=True)


def as_forms(secrets: Iterable[str] | list[bytes]) -> list[bytes]:
    """secret_forms(secrets), unless `secrets` is such a list already."""
    secrets = list(secrets)
    return secrets if all(isinstance(f, bytes) for f in secrets) else secret_forms(secrets)


def scrub(data: bytes, secrets: Iterable[str] | list[bytes]) -> bytes:
    """`data` with every form of every secret (secret_forms) and any Harbor mask replaced by
    REDACTED. `secrets` may be secret_forms() already."""
    forms = as_forms(secrets)
    for form in forms:
        data = data.replace(form, REDACTED.encode())
    return MASKED.sub(f'"{REDACTED}"'.encode(), data)


def _scrub_stream(src: Path, out: Any, forms: list[bytes]) -> None:
    """scrub() of a file in CHUNK pieces: the last (longest form - 1) bytes wait for the next
    piece, so a secret across a boundary is still found."""
    keep = max([len(f) for f in forms] + [16]) - 1
    carry = b""
    with src.open("rb") as f:
        while chunk := f.read(CHUNK):
            buf = scrub(carry + chunk, forms)
            out.write(buf[:-keep] if len(buf) > keep else b"")
            carry = buf[-keep:] if len(buf) > keep else buf
    out.write(scrub(carry, forms))


def write_scrubbed(path: Path, data: bytes | Path, secrets: Iterable[str] | list[bytes]) -> None:
    """`data` (bytes, or a file read in pieces) scrubbed into `path`, through a TMP_SUFFIX file
    that is removed if the write fails."""
    forms = as_forms(secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + TMP_SUFFIX)
    try:
        with temporary.open("wb") as out:
            if isinstance(data, Path):
                _scrub_stream(data, out, forms)
            else:
                out.write(scrub(data, forms))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def safe_file(root: Path, rel: str | Path) -> Path | None:
    """`root / rel` when it is a regular file inside `root`: no absolute path, no `..`, no
    symlink at any level; else None."""
    rel = Path(rel)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        return None
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            return None
    base = root.resolve()
    return path if path.is_file() and path.resolve().is_relative_to(base) else None


def safe_files(src: Path, names: Iterable[str]) -> list[Path]:
    """The regular files `names` select under `src` (a `*` part matches one level; a folder
    gives every file in it), never through a symlink at any level and never outside `src`."""
    base = src.resolve()
    out: list[Path] = []
    for name in names:
        level = [src]
        for part in Path(name).parts:
            matches = []
            for folder in level:
                if folder.is_symlink() or not folder.is_dir():
                    continue
                found = sorted(folder.glob(part)) if "*" in part else [folder / part]
                matches += [p for p in found if not p.is_symlink() and p.exists()]
            level = matches
        for path in level:
            if path.is_file():
                out.append(path)
                continue
            for top, dirs, files in os.walk(path, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not (Path(top) / d).is_symlink())
                out += [Path(top) / f for f in sorted(files)
                        if not (Path(top) / f).is_symlink() and (Path(top) / f).is_file()]
    return [p for p in dict.fromkeys(out) if p.resolve().is_relative_to(base)]


def keep_redacted(src: Path, dest: Path, names: Iterable[str],
                  secrets: Iterable[str] | list[bytes]) -> None:
    """keep_results() for files that leave the machine: safe_files() only, each one written
    through scrub() in pieces."""
    forms = as_forms(secrets)
    for file in safe_files(src, names):
        write_scrubbed(dest / file.relative_to(src), file, forms)


def redact_env(config: dict) -> dict:
    """A dumped TrialConfig with every secret env value (secret-looking name, or the model key)
    that is not a `${NAME}` template replaced by REDACTED, so Harbor's masks never leave."""
    agent = config.get("agent") or {}
    keys = {agent.get("model_api_key_name")} - {None}
    for part in ("agent", "verifier", "environment", "user_agent"):
        env = (config.get(part) or {}).get("env")
        if isinstance(env, dict):
            for k, v in env.items():
                if v and (k in keys or is_sensitive_env_key(k)) and not TEMPLATE.fullmatch(v):
                    env[k] = REDACTED
    return config


def results_dir() -> Path | None:
    """`$LEGION_RESULTS_DIR/<swarm>`, where results outlive the worker; None when unset."""
    root = os.environ.get(RESULTS_ENV)
    return Path(root) / os.environ.get("SWARM", "swarm") if root else None


def keep_results(src: Path, dest: Path, names: Iterable[str]) -> None:
    """Copy `names` (files or folders, relative to `src`; `*` matches one level) from `src` to the
    same places under `dest`, links as links, missing ones skipped. A failure is logged: a run
    without its copy is still a run."""
    try:
        for name in names:
            for path in sorted(src.glob(name)) if "*" in name else [src / name]:
                target = dest / path.relative_to(src)
                if path.is_dir() and not path.is_symlink():
                    shutil.copytree(path, target, symlinks=True, dirs_exist_ok=True)
                elif path.exists() or path.is_symlink():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target, follow_symlinks=False)
    except OSError as e:
        log.warning("results of %s not kept in %s: %s", src, dest, e)


class IncarnationRecord:
    """`<folder>/<incarnation>.json`, one per worker launch: its Slurm job, host, start, the
    agents placed on it and, once it exits through `Worker.run`, `ended_at` and `exit` (drained
    or preempted). A record without an exit is a worker that was killed or lost; two records of
    one worker are a relaunch, whose Trials reuse their names (huggingface/legion#121). The
    folder is `<results dir>/_workers/<worker id>` on Slurm, `<WORK_ROOT>/_harbor/_workers/
    <worker id>` locally (legion.results). A failed write is logged: a run without its record
    is still a run."""

    def __init__(self, folder: Path | None, worker: str, incarnation: str | None) -> None:
        self.path = folder / f"{incarnation}.json" if folder is not None and incarnation else None
        self.doc: dict[str, Any] = {
            "worker": worker, "job_id": os.environ.get("SLURM_JOB_ID"),
            "host": socket.gethostname(), "started_at": datetime.now(UTC).isoformat(),
            "ended_at": None, "exit": None, "agents": []}

    def write(self, agents: Iterable[str] = (), exit: str | None = None) -> None:
        if self.path is None:
            return
        self.doc["agents"] = sorted(set(self.doc["agents"]) | set(agents))
        if exit is not None:
            self.doc.update(exit=exit, ended_at=datetime.now(UTC).isoformat())
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.path, self.doc)
        except OSError as e:
            log.warning("incarnation record %s not written: %s", self.path, e)


class HarborHost:
    def __init__(self, root: Path, emit: Callable[[str, dict], None] | None = None,
                 folders: Callable[[str], Awaitable[Path]] | None = None,
                 controller: Callable[[str, str, dict], Awaitable[Any]] | None = None,
                 capped: Callable[[str], bool] | None = None) -> None:
        self.root = Path(root)  # bundle, sources, resource state and exports
        self.emit = emit  # (agent, {"resource", "kind", "data"}): a resource's event
        # version -> the run's tools and resources folders unpacked here (ToolsManager.folder)
        self.folders = folders
        # the worker's controller_call(agent, entry, args): a call as that agent (its own token)
        self.controller = controller
        self.capped = capped  # the worker's: an agent's cost reached loop.while.agent_usd
        self.resources: Any = None  # legion.harbor Resources, started; None until prepared
        self.bundle: Any = None  # the vendored ToolBundle; None: the run has no tools
        self.task_path: Path | None = None  # the pinned task, downloaded for every agent here
        # every secret a Trial on this worker held (agents' resource tokens, rotated gateway
        # tokens): a kept file of one agent must not hold another's (secrets())
        self.held: set[str] = set()
        self.task_paths: dict[str, Path] = {}  # or one task per agent (sources.pin_tasks)
        self._prepared: asyncio.Task | None = None

    async def prepare(self, spec: TypeSpec) -> None:
        """Once per worker; concurrent Trial starts wait for the same attempt."""
        t = self._prepared
        if t is None or (t.done() and (t.cancelled() or t.exception() is not None)):
            t = self._prepared = asyncio.create_task(self._prepare(spec), name="harbor-host")
        await asyncio.shield(t)

    async def _prepare(self, spec: TypeSpec) -> None:
        from harbor.models.task.id import GitTaskId

        from legion.harbor import sources
        from legion.harbor.resources import Resources, for_backend
        from legion.harbor.spec import Spec
        from legion.harbor.tools.bundle import build_tool_bundle

        h = spec.harbor
        config = Spec.model_validate(h.config)
        if h.folders and self.folders is not None:  # shipped by `legion launch`, not the paths
            d = await self.folders(h.folders)
            config.tools_dir, config.resources_dir = d / "tools", d / "resources"
        if config.environment.backend == "hf-sandbox":
            # every sandbox call runs in a thread (asyncio.to_thread); the default pool has
            # about 6 on 2 vCPUs, so N agents' commands would queue behind each other
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(
                2 * spec.agents_per_worker + 8, thread_name_prefix="harbor"))
        self.root.mkdir(parents=True, exist_ok=True)
        if h.tools_sha256 and self.bundle is None:
            bundle = await asyncio.to_thread(build_tool_bundle, config.tools_dir, config.tools,
                                             self.root / "tools.tar.gz")
            if bundle.sha256 != h.tools_sha256:
                raise RuntimeError(f"the tools built here ({bundle.sha256[:12]}) are not the "
                                   f"run's ({h.tools_sha256[:12]}): {config.tools_dir} differs")
            self.bundle = bundle
        if per_agent := h.task.get("tasks"):  # each Trial gets only its own (adapters/harbor.py)
            if not self.task_paths:
                tasks = [sources.ResolvedTask(GitTaskId.model_validate(t), h.task["registry_commit"],
                                              h.task["dataset"]) for t in per_agent.values()]
                paths = await sources.download_tasks(tasks, self.root / "sources")
                self.task_paths = dict(zip(per_agent, paths, strict=True))
        elif self.task_path is None:
            task = sources.ResolvedTask(GitTaskId.model_validate(h.task["task"]),
                                        h.task["registry_commit"], h.task["dataset"])
            self.task_path = await sources.download_task(task, self.root / "sources")
        if self.resources is None:
            name = spec.resolved_model.inference.key_env if spec.resolved_model else None
            key = secret_env().get(name) if name else None
            # a resource without the add hook gets the type's roster, as the upstream launcher
            # gives it; one with it is told each agent placed here (adapters/harbor.py)
            options = for_backend(h.resources, config.environment.backend)
            with exposed():  # the plugins read their tokens (token_env) from os.environ
                resources = Resources(
                    config.resources_dir, options, run_dir=self.root,
                    agents=[name for name, role in h.roster.items() if role == h.role],
                    secrets=[key] if key else [],
                    required=self.bundle.manifest["requires"] if self.bundle else (),
                    incremental=True)
            for provider in resources.providers.values():
                if hasattr(provider, "controller"):  # resources.spawn: calls as one agent
                    provider.controller = self.controller
                if hasattr(provider, "capped"):  # resources.gateway
                    provider.world = resources.providers.get("world")
                    provider.board = resources.providers.get("message_board")
                    if self.capped is not None:
                        provider.capped = self.capped
            try:
                await resources.start()
            except BaseException:
                await resources.finish()
                raise
            if self.emit is not None:
                resources.watch(self.emit)
            for w in resources.watchers:  # a resource that dies is logged; its binds stay
                w.add_done_callback(lambda t: t.cancelled() or log.error("%s", t.exception()))
            self.resources = resources

    async def close(self, store: Any = None, prefix: str = "") -> None:
        """Export and stop the resources (the worker exits); the exports go to the results
        dir too, when there is one, and with a bucket `store` to `<prefix>/resources/...`
        (the worker's `<swarm>/_workers/<worker id>`), every secret value replaced."""
        if self._prepared is not None:
            self._prepared.cancel()
            await asyncio.gather(self._prepared, return_exceptions=True)
        if self.resources is not None:
            await self.resources.finish()
            if (results := results_dir()) is not None:
                worker = os.environ.get("WORKER_ID", "worker")
                await asyncio.to_thread(keep_results, self.root, results / worker,
                                        ["resources"])
            if store is not None:
                try:
                    await asyncio.wait_for(asyncio.to_thread(self._push_exports, store, prefix),
                                           EXPORT_PUSH_TIMEOUT)
                except Exception as e:  # noqa: BLE001 - the worker must still exit
                    log.warning("resource exports not pushed to the bucket: %s",
                                type(e).__name__)

    def remember(self, secrets: Iterable[str]) -> None:
        """Add a Trial's secrets (trial_secrets, as it starts) to what secrets() returns."""
        self.held |= set(secrets)

    def secrets(self) -> set[str]:
        """Every secret this worker holds: the Trials' (remember), the resources' own and their
        providers' credentials (provider_secrets), and the worker's (secret_values)."""
        objects = []
        if self.resources is not None:
            objects = [self.resources, *getattr(self.resources, "providers", {}).values()]
        values = set(getattr(self.resources, "secrets", None) or ())
        return secret_values(values=self.held | values | provider_secrets(*objects))

    def _push_exports(self, store: Any, prefix: str) -> None:
        """Each file a resource's export recorded (Resources.finish: the board's board.jsonl and
        channels.json), if it is a regular file under `<root>/resources` (safe_file), scrubbed of
        secrets(); one retry when the upload fails."""
        files = sorted({path for record in self.resources.records.values()
                        for path in (record.get("artifacts") or {}).values()})
        base, found = self.root / "resources", []
        if base.is_symlink():
            return
        for name in files:
            rel = Path(name)
            if rel.parts[:1] == ("resources",) and len(rel.parts) > 1 and (
                    file := safe_file(base, Path(*rel.parts[1:]))):
                found.append((rel, file))
        if not found:
            return
        forms = secret_forms(self.secrets())
        with tempfile.TemporaryDirectory() as tmp:
            staged = []
            for rel, file in found:
                write_scrubbed(Path(tmp) / rel, file, forms)
                staged.append((Path(tmp) / rel, f"{prefix.rstrip('/')}/{rel.as_posix()}"
                               if prefix else rel.as_posix()))
            try:
                store.upload(staged)
            except Exception:  # noqa: BLE001 - one retry, then the caller logs it
                time.sleep(2)
                store.upload(staged)

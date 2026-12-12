"""Swarm operations shared by the `legion` CLI and Python callers: read an experiment folder
(`read_spec`), check it, `launch` it (create or resume; `up` first starts the run's controller
and world when none answers), `update` the running swarm and `stop` it (`down` ends the
controller and world after a release), all through `legion.client.Client`. Nothing here prints
or asks: results are returned, refusals raise SpecError, failed controller calls raise
ClientError.

    spec = read_spec("exp/spec.yaml", env_files)
    done = launch(Client(), spec, "exp/spec.yaml")
"""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import ValidationError

from legion.buckets import resolve_bucket_id
from legion.client import Client, ClientError, local_run
from legion.hub_retry import HubStopped, retry, transient
from legion.models import (
    STOP_SLACK_S,
    VERIFY_WAIT,
    SwarmSpec,
    loop_refusals,
    parse_duration,
    selector_enabled,
)
from legion.speccli import Spec, validation_lines
from legion.specrender import render, source_of


class SpecError(Exception):
    """A spec that cannot be applied: the lines say why (printed to stderr by the CLI).
    `done`: what `launch` did or found before refusing (the keys it returns), to show first."""

    def __init__(self, lines: list[str], done: dict[str, Any] | None = None) -> None:
        super().__init__("; ".join(lines))
        self.lines, self.done = lines, done or {}


class BucketPreparationError(SpecError):
    """A bucket failure before the controller or workers are started."""


def _read_rel(base: Path, rel: str, where: str) -> str:
    """The text of `rel` (relative to the spec's folder `base`); SpecError when missing."""
    src = base / rel  # an absolute `rel` replaces `base`
    if not src.is_file():
        raise SpecError([f"{where} {src} not found"])
    return src.read_text(encoding="utf-8")


def read_spec(spec_file: str, env_files=(), sources: dict[str, str] | None = None,
              overrides: dict | None = None, task_cache=None) -> SwarmSpec:
    """Read a spec (${VAR} from --env files and the environment substituted:
    legion.specrender, `sources` filled) and inline each type's
    system_prompt_file (plus system_prompt_append_file) and loop prompt files, and the comms
    kickoff and protocol files (relative to the spec file). A Harbor spec (the upstream YAML plus
    legion's blocks: a top-level `task:`) is compiled instead (`harbor_spec`). Raises SpecError."""
    path = Path(spec_file)
    try:
        data = render(path, env_files, sources, overrides)
        if isinstance(data, dict) and "task" in data:
            return harbor_spec(path, env_files, data=data, task_cache=task_cache)
        spec = SwarmSpec.model_validate(data)
    except ValidationError as e:
        model = Spec if isinstance(data, dict) and "task" in data else SwarmSpec
        raise SpecError(validation_lines(e, model, spec_file)) from None
    except ValueError as e:  # an unset ${VAR}, a bad --env line
        if isinstance(e, HubStopped) or task_cache is not None and transient(e):
            raise
        raise SpecError([f"{spec_file}: {e}"]) from None
    except (OSError, yaml.YAMLError) as e:  # unreadable file, broken YAML (a save in progress)
        if isinstance(e, HubStopped) or task_cache is not None and transient(e):
            raise
        raise SpecError([f"{spec_file}: {' '.join(str(e).split())}"]) from None
    base = path.parent
    for name, ts in spec.types.items():
        if ts.system_prompt_file and ts.system_prompt is None:
            ts.system_prompt = _read_rel(base, ts.system_prompt_file,
                                         f"type {name}: system_prompt_file")
        if ts.system_prompt_append_file:
            ts.system_prompt = ((ts.system_prompt or "").rstrip("\n") + "\n\n" + _read_rel(
                base, ts.system_prompt_append_file, f"type {name}: system_prompt_append_file")
                                ).lstrip("\n")
        for lp, where in ((ts.loop, "loop"), (ts.loop and ts.loop.final, "loop.final")):
            if lp is not None and lp.prompt_file and lp.prompt is None:
                lp.prompt = _read_rel(base, lp.prompt_file, f"type {name}: {where}: prompt_file")
    c = spec.comms
    if c is not None:  # kickoff and protocol files, next to the spec (docs/comms.md)
        if c.kickoff_file:
            c.kickoff = _read_rel(base, c.kickoff_file, "comms.kickoff_file:")
        c.protocols_text = [_read_rel(base, f, "comms.protocols:") for f in c.protocols]
    w = spec.world
    if w is not None and w.command is not None:  # the world runs in its dir (docs/world.md)
        d = Path(w.dir or ".")
        w.dir = str((d if d.is_absolute() else path.parent / d).resolve())
        if not Path(w.dir).is_dir():
            raise SpecError([f"world.dir: {w.dir} not found"])
    return spec


def harbor_spec(path: Path, env_files=(), *, data=None, task_cache=None) -> SwarmSpec:
    """A Harbor spec as legion runs it, done here on the operator's machine as the upstream
    launcher does: load it (${VAR} from the environment, then the --env files), pin the task to
    one revision and build the tool bundle, whose sha every worker checks against the bundle it
    builds, then compile it (legion.harbor.spec.compile_spec). The tools and resources folders
    go to the workers packed (`pack_folders`, uploaded by `check_spec`'s caller as the swarm's
    tools version); the compiled spec names that version."""
    import asyncio
    import tempfile

    from legion.harbor import sources
    from legion.harbor.spec import Spec, compile_spec, pack_folders
    from legion.harbor.tools.bundle import build_tool_bundle
    from legion.specrender import read_env_file
    from legion.tools.loader import ToolsError

    env = {**os.environ, **{k: v for f in env_files for k, v in read_env_file(f).items()}}
    spec = Spec.load(path, env, data=data)
    # a list selector gives one task per agent: consecutive names, one type (sources.pin_tasks)
    one_type = spec.naming == "consecutive-id" and not spec.agents.roles
    names = list(spec.agents.roster()) if one_type else []
    def resolve_task():
        async def pin():
            token = sources.dataset_cache.set(task_cache)
            try:
                return await sources.pin_tasks(spec.task, names)
            finally:
                sources.dataset_cache.reset(token)

        try:
            task = retry(lambda: asyncio.run(pin()), stop=task_cache.stop if task_cache else None)
        except Exception as e:
            if isinstance(e, HubStopped) or task_cache is not None and transient(e):
                raise
            raise SpecError([(f"{path}: task: cannot pin {spec.task.repo} "
                              f"({spec.task.selector}@{spec.task.revision}): {e}")]) from e
        try:
            task.update(retry(lambda: asyncio.run(sources.verify_waits(task)),
                              stop=task_cache.stop if task_cache else None))
        except Exception as e:
            if isinstance(e, HubStopped) or task_cache is not None and transient(e):
                raise
            raise SpecError([(f"{path}: task: cannot read the pinned task's task.toml "
                              f"({spec.task.selector}@{spec.task.revision}): {e}")]) from e
        return task

    task_key = spec.task.model_dump(mode="json", exclude={"secrets"})
    cache_key = json.dumps([task_key, names if not isinstance(spec.task.selector, str) else []], sort_keys=True)
    task = task_cache.get_task(cache_key, resolve_task) if task_cache is not None else resolve_task()
    bundle = None
    if spec.tools:
        try:
            with tempfile.TemporaryDirectory() as d:  # only its sha and manifest go in the spec
                bundle = build_tool_bundle(spec.tools_dir, spec.tools, Path(d) / "tools.tar.gz")
        except Exception as e:  # noqa: BLE001 - the folder's modules are imported to list them
            raise SpecError([f"{path}: tools: {e}"]) from None
    try:
        folders = pack_folders(spec.tools_dir, spec.resources_dir).version
    except ToolsError as e:  # a link inside a folder, or over the bundle limits
        raise SpecError([f"{path}: tools_dir, resources_dir: {e}"]) from None
    return compile_spec(spec, task, bundle, folders)


def keep_pins(old: SwarmSpec, spec: SwarmSpec) -> None:
    """A Harbor type keeps the task revision its run pinned while the spec names the same task
    (a branch that moved since is not a change), and the folder paths it was launched from
    while the folders' content is the same (the run folder moved or copied, `--ref`'s copy:
    workers unpack the shipped folders). With `naming: consecutive-id` the roster (every role's
    agents, compiled from the file's counts) keeps the running agents of each role whose live
    replicas and ramp were kept (`keep_replicas` first), so teammates are never told of agents
    that do not exist; a count change that would rename running agents is refused. With words
    there is no roster in the file: each assign carries the run's agents (reconcile.harbor_roster).
    A type whose agents each run their own task keeps its pinned map, so a resize is refused.
    Changes `spec` in place."""
    if any(ts.harbor for ts in spec.types.values()) and old.naming != spec.naming:
        raise SpecError([(f"naming: the run names its agents `{old.naming}`, the file "
                          f"`{spec.naming}`: names never change in a run: launch a new run "
                          f"(`legion launch {old.swarm}` still resumes this one as it is)")])
    if spec.naming == "consecutive-id":
        kept = {old.types[n].harbor.role for n, ts in spec.types.items() if n in old.types
                and ts.harbor and old.types[n].harbor and ts.replicas == old.types[n].replicas
                and ts.replicas_ramp == old.types[n].replicas_ramp}
        running = next((t.harbor.roster for t in old.types.values() if t.harbor), {})  # run-wide
        new = next((t.harbor.roster for t in spec.types.values() if t.harbor), {})

        def first(roster):  # role -> its first name
            return {r: a for a, r in reversed(roster.items())}

        if moved := [r for r, a in first(running).items() if first(new).get(r, a) != a]:
            # consecutive names run across the roles: another count would rename running agents
            where = ", ".join(f"role {r}" for r in moved)
            raise SpecError([(f"agents.roles: a count change before {where} renumbers its "
                              "agents (names run agent-001, ... across the roles in order): "
                              "change only the last role's count, or launch a new run")])
        for ts in spec.types.values():
            if ts.harbor:  # a role's names: its role label in the run-wide roster
                ts.harbor.roster = {
                    **{a: r for a, r in running.items() if r in kept},
                    **{a: r for a, r in ts.harbor.roster.items() if r not in kept}}
    for name, ts in spec.types.items():
        was = old.types.get(name)
        if not (ts.harbor and was and was.harbor):
            continue
        if was.harbor.config["task"] == ts.harbor.config["task"]:
            ts.harbor.task = was.harbor.task
        # one task per agent (sources.pin_tasks): the map must cover the agents the run keeps
        if (tasks := ts.harbor.task.get("tasks")) and set(tasks) != set(ts.harbor.names()):
            raise SpecError([(f"type {name}: its selector gives one task to each of "
                              f"{', '.join(tasks)}, and the update would run "
                              f"{', '.join(ts.harbor.names()) or 'none'}: a type with one task "
                              "per agent can't be resized in a run: launch a new run")])
        if was.harbor.folders is not None and was.harbor.folders == ts.harbor.folders:
            for key in ("tools_dir", "resources_dir"):
                ts.harbor.config[key] = was.harbor.config[key]


def _unfed(spec: SwarmSpec, ts, src: str) -> str | None:
    """Why `src` in a type's `loop.on` can never wake its loop; None when the board feeds it."""
    if not src.startswith("message_board."):
        return "no feeder: only message_board.* wakes are fed (the message_board resource)"
    # shortcut: not checked against resources.message_board.wake (the plugin's kinds)
    return None if "message_board" in ts.harbor.resources else (
        "no feeder: the run has no message_board resource")


def loop_problems(spec: SwarmSpec) -> tuple[list[str], list[str]]:
    """(refusals, warnings): loop settings this version cannot run, and `on:` sources that
    have no feeder."""
    refused = [f"refused: {r}" for r in loop_refusals(spec)]
    warnings = [f"warning: type {name}: loop.on {src}: {why}"
                for name, ts in spec.types.items() for src in (ts.loop.on if ts.loop else [])
                if (why := _unfed(spec, ts, src))]
    return refused, warnings


UNENFORCED = ("warning: resources.message_board.rules are not enforced: agents reach the board "
              "over the network (transport http), which has no rule proxy")


def check_spec(spec: SwarmSpec, spec_file: str):
    """(the folder's packed tools bundle or None, warnings), or SpecError with the loop
    settings this version cannot run or a bad tools folder (`done["warnings"]` then)."""
    from legion.tools.loader import ToolsError
    from legion.tools.spec import prepare

    refused, warnings = loop_problems(spec)
    if refused:
        raise SpecError(refused)
    if any(ts.harbor and (board := ts.harbor.resources.get("message_board") or {})
           and board.get("rules") and board.get("transport") == "http"
           for ts in spec.types.values()):
        warnings.append(UNENFORCED)
    try:
        return prepare(spec, spec_file), warnings
    except ToolsError as e:
        raise SpecError([f"{spec_file}: tools: {e}"], {"warnings": warnings}) from None


def role_lines(spec: SwarmSpec) -> list[str]:
    """Each Harbor role's resolved harness, model and backend, as `launch` and `init` print them."""
    return [f"role {name}: harness {ts.harbor.config.get('harness', 'pi')}, model {ts.model}, "
            f"backend {(ts.harbor.config.get('environment') or {}).get('backend', 'podman')}"
            for name, ts in spec.types.items() if ts.harbor]


def provider_backed(spec: SwarmSpec) -> bool:
    """A type's model is on a block preflight probes (not `preflight: false`)."""
    return any(ts.resolved_model is not None and ts.resolved_model.inference.preflight
               for ts in spec.types.values())


def has_servers(spec: SwarmSpec) -> bool:
    """The spec has an inference block whose servers legion starts (`hf_jobs`)."""
    from legion.controller.servers import server_kind

    return any(ts.resolved_model is not None and server_kind(ts.resolved_model.inference)
               for ts in spec.types.values())


SERVERS_POLL_S = 10.0  # s between `wait_servers`' checks
SERVERS_SAY_S = 120.0  # s between its progress lines when nothing changed


def server_line(r: dict) -> str:
    """One server as launch, serve and status print it."""
    job = f"job {r['job_id']} {r['stage'] or '-'}" if r.get("job_id") else "no job"
    if r.get("message") and r["state"] == "starting":
        job += f" ({r['message']})"
    return (f"server {r['model']} ({r['kind']} {r['flavor']}) replica {r['replica']}: {job}, "
            f"{r['state']}" + (f", {r['url']}" if r.get("url") and r["state"] == "ready" else "")
            + (f": {r['error']}" if r.get("error") else ""))


def server_groups(spec: SwarmSpec) -> tuple[set[str], float]:
    """The keys of the spec's server groups, and how long to wait for them at most: their
    longest `startup_timeout` plus 5 minutes (the controller ends a startup at its
    `startup_timeout`; this only covers a controller that stopped checking)."""
    from legion.controller.servers import groups

    gs = groups(spec)
    return ({g.key for g in gs},
            max(parse_duration(g.block.startup_timeout).total_seconds() for g in gs) + 300)


def wait_servers(spec: SwarmSpec, rows: list[dict], poll: Callable[[], list[dict]],
                 say: Callable[[str], None]) -> list[dict]:
    """Wait until every server of the spec's groups is `ready` (`rows`, then `poll()`: the
    swarm's, which may hold groups an earlier spec used), saying each change (and every
    SERVERS_SAY_S); returns its rows. SpecError when one fails or is stopped, or after the
    wait's limit (`server_groups`)."""
    keys, limit = server_groups(spec)
    rows = [r for r in rows if r["group"] in keys]
    seen: dict[tuple, tuple] = {}
    t0 = last = time.monotonic()
    while True:
        now = time.monotonic()
        for r in rows:
            key, state = (r["group"], r["replica"]), (r["job_id"], r["stage"], r["state"],
                                                       r.get("message"))
            if seen.get(key) != state or now - last >= SERVERS_SAY_S:
                seen[key], last = state, now
                say(f"{server_line(r)} ({int(now - t0)} s)")
        if bad := [r for r in rows if r["state"] in ("failed", "stopped")]:
            raise SpecError([*sorted({f"server {r['model']}: {r['error'] or r['state']}"
                                      for r in bad})])
        if rows and all(r["state"] == "ready" for r in rows):
            return rows
        if now - t0 > limit:
            raise SpecError([f"servers: not ready after {int(limit)} s"])
        _sleep(SERVERS_POLL_S)
        rows = [r for r in poll() if r["group"] in keys]


def start_servers(api: Client, spec: SwarmSpec, say: Callable[[str], None] = lambda _: None,
                  cancel: bool = True) -> list[dict]:
    """Start the spec's `hf_jobs` servers through the controller (it reuses running ones) and
    wait until they answer. A failure raises SpecError, after cancelling them (`cancel`)."""
    try:
        return wait_servers(spec, api.start_servers(spec), lambda: api.servers(spec.swarm), say)
    except SpecError as e:
        if cancel:
            with contextlib.suppress(Exception):
                api.stop_servers(spec.swarm)
        raise SpecError([*e.lines, "the inference servers did not start"
                         + (" (cancelled)" if cancel else "")]) from None


def preflight_lines(results: list[dict]) -> list[str]:
    """One line per probed model: `MODEL: ok|unverified|FAIL[ N ms][ (error)]`."""
    return [f"{r['model']}: " + ("unverified" if r.get("unverified") else "ok" if r["ok"] else "FAIL")
            + (f" {r['latency_ms']} ms" if r.get("latency_ms") is not None else "")
            + (f" ({r['error']})" if r.get("error") else "") for r in results]


def probe_targets(spec: SwarmSpec) -> set[tuple]:
    """What preflight probes per type: its model on its block, sent as `request_model` to its
    endpoints, with the block's key, headers and explicit thinking settings. An update probes
    again when this changes."""
    return {(r.qualified, r.request_model, tuple(r.inference.endpoints), r.inference.key_env,
             r.inference.api_format, tuple(sorted(r.headers.items())),
             tuple(sorted((r.inference.thinking_template_kwargs() or {}).items())))
            for ts in spec.types.values()
            if (r := ts.resolved_model) is not None and r.inference.preflight}


def unprobed(spec: SwarmSpec) -> list[str]:
    """The models requiring a preflight result, including configuration opt-outs."""
    return sorted({ts.resolved_model.qualified for ts in spec.types.values()
                   if ts.resolved_model is not None})


def source_header(spec_file: str | Path | None) -> dict[str, str]:
    """`X-Legion-Source` for an apply (spec history): who applied it and, when the spec's
    folder is in a git repo, its commit, branch and whether the folder has local changes."""
    src: dict[str, Any] = {"by": os.environ.get("USER")}
    if spec_file is not None:
        d = str(Path(spec_file).resolve().parent)
        try:
            git = lambda *a: subprocess.run(["git", "-C", d, *a], check=False,
                                            capture_output=True, text=True, timeout=10)
            head = git("rev-parse", "HEAD")
            if head.returncode == 0:
                src["git_sha"] = head.stdout.strip()
                src["ref"] = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
                src["dirty"] = bool(git("status", "--porcelain", "--", ".").stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass  # no git: `by` only
    return {"X-Legion-Source": json.dumps(src)}


def resume_diff(old: SwarmSpec, spec: SwarmSpec) -> list[str]:
    """What `launch` on a stored swarm refuses: the folder's spec against the stored one,
    without the live replicas (the ramp rewrites them) and `world.dir` (absolute: the same
    folder copied elsewhere) and a Harbor type's task revision and folder paths (`keep_pins`).
    Changes `spec` in place."""
    from legion.live import diff_specs, keep_replicas

    keep_replicas(old, spec)
    keep_pins(old, spec)
    if old.world is not None and spec.world is not None:
        spec.world.dir = old.world.dir
    return diff_specs(old, spec)


def is_swarm_name(target: str) -> bool:
    """`legion launch TARGET`: no file, no path and no .yaml name: a stored swarm to resume."""
    return not Path(target).exists() and "/" not in target \
        and not target.endswith((".yaml", ".yml"))


def prepare_bucket(spec: SwarmSpec, env: Mapping[str, str], cache=None) -> None:
    """Resolve and create a configured bucket before launch, on every compute backend.
    The spec keeps only its qualified ID; the explicit billing namespace is unchanged."""
    if not spec.bucket_id:
        return
    from huggingface_hub import get_token

    token = env.get("HF_TOKEN") or get_token()
    try:
        def prepare():
            hf = _hf_api(env)
            bucket_id = (cache.resolve_bucket(spec.bucket_id, spec.namespace, token, hf) if cache else
                         retry(lambda: resolve_bucket_id(spec.bucket_id, spec.namespace, hf)))
            retry(lambda: hf.create_bucket(bucket_id, private=True, exist_ok=True),
                  stop=cache.stop if cache else None)
            if cache:
                cache.invalidate_missing_bucket((spec.bucket_id, spec.namespace, token))
            return bucket_id

        key = (spec.bucket_id, spec.namespace, token)
        spec.bucket_id = cache.get("create", key, prepare) if cache else prepare()
    except HubStopped:
        raise
    except Exception as e:
        raise BucketPreparationError([f"bucket {spec.bucket_id}: {type(e).__name__}: {e}"]) from e


def launch(api: Client, spec: SwarmSpec, spec_file: str, *, env_files=(),
           source: dict[str, str] | None = None, types: list[str] | None = None, agents: list[str] | None = None,
           preflight: bool | None = None, strict: bool = False,
           checked: tuple[Any, list[str]] | None = None,
           say: Callable[[str], None] = lambda _: None, hold: bool = False,
           start_controller: bool = True, overrides: dict | None = None, init_cache=None) -> dict[str, Any]:
    """`legion launch` (docs/live.md "Lifecycle") on a spec read with `read_spec`. First, when
    no controller answers (always with `compute: local`): `up` starts the run's controller
    (and world), which restores its checkpoint. Missing on the controller: created; refused
    when its bucket already holds agents of that name. Present: its holds (all, or
    `types`/`agents`) and release are lifted; refused when the spec differs from the stored
    one (replicas aside). Preflight runs by default when the spec names a provider-backed
    model. Returns, in this order, what applies: "warnings"; "local" (the local run `up`
    started) or "up" (the jobs it started); "resumed" (the holds left) or "preflight" (the
    report) / "unverified" (models not probed), "tools" (the upload reply, plus "bytes") and
    "status" (the new swarm's). Refusals raise SpecError with these keys so far in `done`, as
    do failed controller calls. `checked`: `check_spec`'s result when the caller already has
    it. `env_files` also go to `up`; `say` gets its waiting lines. A local run is ended again
    when the launch fails; jobs are not (a refused resume needs the controller for
    `legion update`). `hold` (`legion launch --hold`, Slurm): only start the run's controller
    and world, the controller restoring every swarm held and released (as `legion stop
    --release`), so `legion update` can change the spec before any worker starts; nothing is
    created or resumed. "held" is the swarm's holds, or None when the controller has no such
    swarm. Refused when a controller already answers. Set `start_controller=False` when
    reconciling a submission whose original controller must still be live."""
    bundle, warnings = checked or check_spec(spec, spec_file)
    done: dict[str, Any] = {"warnings": warnings}
    try:
        try:
            if hold and spec.compute.kind != "slurm":
                raise SpecError([("--hold: Slurm runs only (their controller job restores a "
                                 "checkpoint)")], done)
            if hold and api.answers():
                raise SpecError([(f"--hold: a controller already serves this run: `legion stop "
                                 f"{spec.swarm} --release` first")], done)
            try:
                prepare_bucket(spec, environment(api, env_files), cache=init_cache)
            except BucketPreparationError as e:
                raise BucketPreparationError(e.lines, done) from e
            if spec.compute.kind == "local" or not api.answers():
                if not start_controller:
                    raise SpecError(["the original controller is no longer reachable"], done)
                try:
                    started = up(api, spec, spec_file, env_files, say=say, hold=hold, overrides=overrides)
                except SpecError as e:
                    raise SpecError(e.lines, done) from None
                if started:
                    done["local" if spec.compute.kind == "local" else "up"] = started
            if hold:
                try:
                    status = api.swarm(spec.swarm)["status"]
                    done["held"] = {"swarm": spec.swarm, "held": status["held"]}
                except ClientError as e:
                    if e.status != 404:
                        raise
                    done["held"] = None
                return done
            return _launch(api, spec, spec_file, bundle, done, source, types, agents,
                           preflight, strict, say)
        except ClientError as e:
            raise SpecError([str(e)], done) from None
    except BaseException:  # also Ctrl-C during the preflight
        if "local" in done:  # nothing created: do not leave a controller behind (its end
            end_local(done["local"], api.env, spec)  # cancels the servers it started)
        elif "servers" in done:  # nor GPU jobs
            with contextlib.suppress(Exception):
                api.stop_servers(spec.swarm)
        raise


def _launch(api, spec, spec_file, bundle, done, source, types, agents, preflight, strict,
            say) -> dict[str, Any]:

    def refuse(*lines: str):
        raise SpecError(list(lines), done)

    def stored() -> SwarmSpec | None:
        try:
            return SwarmSpec.model_validate(api.swarm(spec.swarm)["spec"])
        except ClientError as e:
            if e.status == 404:
                return None
            if e.status is None:
                raise
            refuse(f"error {e.status}: {e.detail}")

    old = stored()
    if old is not None:
        from legion.tools.bundle import version_of

        spec.tools_version = version_of(bundle.data) if bundle is not None else None
        if lines := resume_diff(old, spec):
            refuse(*lines, f"the folder's spec differs from swarm {spec.swarm}'s: run "
                   "`legion update` first, then `legion launch`")
        done["resumed"] = api.resume(spec.swarm, types=types, agents=agents)
        return done
    if has_servers(spec):  # hf_jobs: start them and wait, before preflight probes them
        done["servers"] = []
        done["servers"] = start_servers(api, spec, say)
    if preflight is None:
        preflight = provider_backed(spec)
    if preflight:
        # The controller retries transient probes locally with its own endpoints and credentials.
        rep = done["preflight"] = api.preflight(spec)
        if not rep["ok"] or (strict and int(rep.get("unverified") or 0)):
            refuse("preflight failed: not launching (fix the provider or pass --skip-preflight)")
    elif models := unprobed(spec):
        done["unverified"] = models
        if strict:
            refuse("--strict: not launching unverified models")
    spec.tools_version = None
    if bundle is not None:
        up = done["tools"] = {**api.upload_tools(spec.swarm, bundle.data), "bytes": len(bundle.data)}
        spec.tools_version = up["version"]
    done["status"] = api.create(spec, source=source or source_header(spec_file))
    return done


def update(api: Client, spec: SwarmSpec, spec_file: str, *, env_files=(),
           sources: dict[str, str] | None = None,
           preflight: bool | None = None, strict: bool = False, replicas: str = "keep",
           check: bool = False, source: dict[str, str] | None = None,
           say: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
    """`legion update`: apply a spec read with `read_spec` (and its folder's tools) to the
    running swarm (docs/live.md). Returns {"warnings", "probed" (preflight lines, with
    `check`), "kept" (live replica counts kept), "diff" (what changed), "deletes" (what the
    controller would drop, with `check`), "world_tools" (a line or None), "applied"}; raises
    SpecError with the refusal when the folder cannot be applied, and then nothing was changed. Preflight runs
    by default when the spec adds or changes a preflight target.
    `replicas="keep"` keeps the live counts of existing types; `check` runs the controller's
    validation (dry run), stores nothing and names where each changed value came from.
    `sources` (from `read_spec`) names the origins for `check`; `source` replaces the
    `X-Legion-Source` header (--ref). Without `check`, `hf_jobs` servers the spec needs and that
    do not run yet (a changed block or model) are started and waited for first (`say` gets the
    progress); the controller cancels the ones no applied spec uses (controller/servers.py).
    `env_files` is the complete list used by `read_spec`, as for `launch`: it also supplies
    HF_TOKEN for resolving a bare bucket ID."""
    from legion.live import diff_specs, keep_replicas, world_tool_changes

    if replicas not in ("keep", "spec"):
        raise SpecError([f"--replicas {replicas!r}: use keep or spec"])
    bundle, warnings = check_spec(spec, spec_file)
    try:
        old = SwarmSpec.model_validate(api.swarm(spec.swarm)["spec"])
    except ClientError as e:
        if e.status is None:
            raise
        raise SpecError([(f"no swarm {spec.swarm!r} is running on this controller: start it "
                          "with `legion launch`") if e.status == 404
                         else f"error {e.status}: {e.detail}"]) from None
    if spec.bucket_id and "/" not in spec.bucket_id:
        try:
            spec.bucket_id = resolve_bucket_id(
                spec.bucket_id, spec.namespace, _hf_api(environment(api, env_files)))
        except Exception as e:  # noqa: BLE001 - report a Hub lookup failure
            raise SpecError([f"bucket {spec.bucket_id}: {type(e).__name__}: {e}"]) from None
    if has_servers(spec) and not check:
        try:
            start_servers(api, spec, say, cancel=False)  # the running ones serve on
        except ClientError as e:
            raise SpecError([f"servers: error {e.status}: {e.detail}"]) from None
    if preflight is None:  # --check probes every model; updates probe when targets change
        preflight = (bool(probe_targets(spec) - probe_targets(old))
                     or (check and bool(unprobed(spec))))
    probed: list[str] = []
    if preflight:
        try:
            rep = api.preflight(spec)
        except ClientError as e:
            raise SpecError([f"preflight error {e.status}: {e.detail}"]) from None
        probed = [f"preflight {x}" for x in preflight_lines(rep["results"])]
        bad = [line for line, x in zip(probed, rep["results"], strict=True)
               if not x["ok"] and (strict or not x.get("unverified"))]
        if bad:
            raise SpecError([*bad, ("preflight failed: not updating (fix the provider or pass "
                                    "--skip-preflight)")])
    elif strict and ((check and unprobed(spec)) or any(
            (r := ts.resolved_model) is not None and not r.inference.preflight
            for ts in spec.types.values())):
        raise SpecError(["--strict: not updating unverified models"])
    spec.tools_version = None
    names: tuple[list[str], list[str]] | None = None
    if bundle is not None:
        try:
            up = api.upload_tools(spec.swarm, bundle.data)
        except ClientError as e:
            raise SpecError([f"refused: tools upload ({e.status}): {e.detail}"]) from None
        spec.tools_version = up["version"]
        if spec.tools_version != old.tools_version:
            listed = api.tool_bundles(spec.swarm)
            before = next((b["tools"] for b in listed if b["version"] == old.tools_version), [])
            names = (before, up["tools"])
    kept = keep_replicas(old, spec, ramps_only=replicas == "spec")
    keep_pins(old, spec)
    lines = diff_specs(old, spec, names)
    if check:  # `path: old -> new (spec.yaml:41 | run.env WORKER_MEM | default)`
        lines = [f"{x} ({source_of(sources or {}, x.split(':', 1)[0])})" if ": " in x
                 and not x.startswith(("tools:", "prompts changed:")) else x for x in lines]
    out: dict[str, Any] = {"warnings": warnings, "probed": probed if check else [], "kept": kept,
                           "diff": lines, "deletes": [], "world_tools": None, "applied": False}
    if not lines and not check:
        return out
    try:
        reply = api.update(spec, check=check, source=source or source_header(spec_file))
    except ClientError as e:
        raise SpecError([f"refused: {e.detail}"]) from None
    if check:  # the stored spec is untouched: the new manifest is in the reply
        new = SwarmSpec.model_validate(reply["spec"])
        out["deletes"] = reply.get("deletes", [])
    else:
        new = SwarmSpec.model_validate(api.swarm(spec.swarm)["spec"])
    out["world_tools"], out["applied"] = world_tool_changes(old, new), not check
    return out


def stop(api: Client, swarm: str, *, types: list[str] | None = None,
         agents: list[str] | None = None, interrupt: bool = False, reason: str = "",
         release: bool = False, final: bool = False, delete: bool = False,
         confirm: Callable[[], Any] | None = None,
         progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    """`legion stop` (docs/live.md "Lifecycle"). Default: hold the swarm (or `types`/`agents`;
    `interrupt` also cuts running turns) -> {"held": `api.stop`'s reply}; `release` also
    drains every worker and waits (`release_wait`) -> plus {"unsynced": name -> error}.
    `final`: stop the loops of `types` (default every type with one) after a final round ->
    {"loops": replies}. `delete` (after `confirm()`): drop the swarm from the controller ->
    {"deleted": reply}; when `down` would end a job of this run, wait until the swarm is gone
    (`progress` gets its workers) and `down` -> plus {"down": its reply}. Or end this
    directory's local run of it -> {"ended": its record}.
    `release`, once no worker runs: `down` -> plus {"down": its reply}; its SpecError (a failed
    final checkpoint: nothing ended) carries the keys so far. Flags that do not combine raise
    SpecError."""
    if delete:
        if final or release or interrupt or types or agents:
            raise SpecError(["--delete takes only --yes"])
        if confirm is not None:
            confirm()
        if (run := local_run(api.env)) is not None and run.get("swarm") == swarm:
            end_local(run, api.env, live_spec(api, swarm))  # no DELETE first: the bundle is
            return {"ended": run}  # written from the rows it would drop
        spec = api.swarm(swarm)["spec"]
        done = {"deleted": api.delete(swarm)}
        if _kept(api, swarm, spec):  # no job of this run to end
            return done
        while left := [s for s in api.swarms() if s["swarm"] == swarm]:  # its workers drain
            if progress is not None:
                progress(left[0].get("workers_total", 0))
            _sleep(RELEASE_POLL)
        try:  # nothing left for the run's controller job: it ends too
            done["down"] = down(api, swarm, spec)
        except SpecError as e:
            raise SpecError(e.lines, done) from None
        return done
    if final:
        if release or interrupt or agents:
            raise SpecError(["--final takes only --type"])
        spec = api.swarm(swarm)["spec"]
        return {"loops": [api.stop_loop(swarm, t) for t in types
                          or [n for n, ts in spec["types"].items() if ts.get("loop")]]}
    if release and (types or agents):
        raise SpecError(["--release frees the whole swarm: no --type or --agent"])
    local = local_run(api.env) if release else None
    done = {"held": api.stop(swarm, types=types, agents=agents, interrupt=interrupt,
                             reason=reason, release=release)}
    if release:
        try:
            done["unsynced"] = release_wait(api, swarm, progress=progress)
            released = api.swarm(swarm)
        except ClientError as exc:
            # A detached local controller may finish selection and exit between release polls.
            if (exc.status is None and local and local["swarm"] == swarm
                    and (Path(local["run_dir"]) / "run.json").is_file()):
                return {**done, "ended": local}
            raise
        done["success"] = released["status"].get("success")
        try:
            if (selector_enabled(released["spec"].get("selector")) and released["spec"]["compute"]["kind"] != "local"
                    and not done["unsynced"] and released["status"]["types"]
                    and all((t.get("loop") or {}).get("state") == "done"
                            for t in released["status"]["types"].values())):
                try:
                    worker = next(iter((released["spec"].get("types") or {}).values()), {})
                    done["selection"] = api.finalize_selection(swarm, turn_timeout=worker.get("turn_timeout"))
                except ClientError as exc:
                    done["selection"] = {"error": exc.detail or str(exc)}
            done["down"] = down(api, swarm, released["spec"])
        except SpecError as e:
            raise SpecError(e.lines, done) from None
    return done


RELEASE_POLL = 5.0  # s between worker checks while `release_wait` waits
_sleep = time.sleep  # tests replace it


def release_wait(api: Client, swarm: str, *,
                 progress: Callable[[int], None] | None = None) -> dict[str, str]:
    """After `api.stop(swarm, release=True)`: wait until no worker of the swarm runs
    (`progress` gets the count still running at each check), then return the agents whose
    final sync failed (name -> error; empty when every agent synced)."""
    while live := [w for w in api.workers(swarm) if w["job_id"]]:
        if progress is not None:
            progress(len(live))
        _sleep(RELEASE_POLL)
    return (api.swarm(swarm)["status"].get("released") or {}).get("unsynced") or {}


LOCAL_START_S = 120.0  # s `start_local` waits for a local controller to come up
LOCAL_STOP_S = 120.0  # s past its drain grace (SwarmSpec.stop_grace) for the bundle and cleanup
LOCAL_DIR = Path(".legion")  # the local run's data dir and launch.log, in the working directory


def start_local(spec: SwarmSpec, spec_file: str, env_files=(),
                env: Mapping[str, str] = os.environ, overrides: dict | None = None) -> dict | None:
    """`compute: local`: start this machine's controller and workers detached
    (legion.controller.localrun, output in .legion/launch.log) unless a live one in this directory
    already serves the swarm; wait for its `.legion/current`. Returns the run started (its
    `.legion/current` record), or None; SpecError when another swarm's local run is up or the
    controller does not start (the log's tail in the lines)."""
    if env.get("LEGION_URL"):
        return None  # pointed at a controller explicitly
    if (run := local_run(env)) is not None:
        if run.get("swarm") != spec.swarm:
            raise SpecError([(f"a local run of {run.get('swarm')} is up in this directory: "
                              f"`legion stop {run.get('swarm')} --release` first")])
        return None
    # Local startup loads the controller only on this path; keep ordinary CLI imports small.
    from legion.controller.localrun import self_driven, state_env

    env, _ = state_env(env, spec)  # the controller's source YAML can still have a bare bucket_id
    LOCAL_DIR.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "legion.controller.localrun", spec_file, "--no-apply",
           "--data-dir", str(LOCAL_DIR), *(a for f in env_files for a in ("--env", f))]
    if overrides:
        cmd += ["--spec-overrides", json.dumps(overrides, default=str)]
    if self_driven(spec):  # end when every loop is over
        # its stop's drain grace covers the tasks' verifiers (SwarmSpec.stop_grace)
        cmd += ["--until", "idle"]
    with (LOCAL_DIR / "launch.log").open("w") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                start_new_session=True, env=dict(env))
    end = time.monotonic() + LOCAL_START_S
    while time.monotonic() < end:
        if (run := local_run(env)) is not None and run.get("pid") == proc.pid:
            return run
        if proc.poll() is not None:
            break
        _sleep(0.2)
    else:
        proc.terminate()
    log = (LOCAL_DIR / "launch.log").read_text(errors="replace").strip().splitlines()[-20:]
    raise SpecError([*log, "the local controller did not start"])


def live_spec(api: Client, swarm: str) -> SwarmSpec | None:
    """The swarm's spec as its controller holds it; None when it can't be read."""
    try:
        return SwarmSpec.model_validate(api.swarm(swarm)["spec"])
    except Exception:  # noqa: BLE001 - end_local then waits the fallback grace
        return None


def end_local(run: dict, env: Mapping[str, str] = os.environ,
              spec: SwarmSpec | None = None) -> None:
    """SIGTERM a background local run and wait until it is gone: it drains what is left (its
    `spec`'s stop_grace, the tasks' verifiers; unknown: VERIFY_WAIT's), writes the run bundle
    (<run_dir>/run.json) and exits (docs/local.md). Waits up to that grace plus LOCAL_STOP_S."""
    with contextlib.suppress(ProcessLookupError):
        os.kill(run["pid"], signal.SIGTERM)
    wait = (spec.stop_grace if spec is not None else VERIFY_WAIT + STOP_SLACK_S) + LOCAL_STOP_S
    end = time.monotonic() + wait
    while (current := local_run(env)) is not None and current.get("pid") == run["pid"]:
        if time.monotonic() >= end:
            raise SpecError([(f"local run shutdown is still in progress after {wait:g} s; "
                              f"check {run['run_dir']}")])
        _sleep(0.2)


# ---------------------------------------------------------------- the run's controller and world

UP_WAIT_S = 1800.0  # s `up` waits for the controller (a Slurm job may pend ~15 min for a node)
STOP_WAIT_S = 660.0  # s `down` waits for the world to save and end after its SIGTERM
JOB_POLL_S = 5.0
SLURM_ROLES = {"world": "WORLD", "controller": "CTL"}  # run.env <P>_PARTITION/_QOS/_CPUS/_MEM


def _run_dir(api: Client) -> Path | None:
    d = api.env.get("LEGION_RUN_DIR")
    return Path(d).resolve() if d else None


def environment(api: Client, env_files=()) -> dict[str, str]:
    """The environment, then the env files (later wins), as `read_spec` reads them."""
    from legion.specrender import read_env_file

    return {**api.env, **{k: v for f in env_files for k, v in read_env_file(f).items()}}


def _secret_names(spec: SwarmSpec) -> list[str]:
    """The secrets the spec names: provider keys, the board invite, the world token, types'."""
    names = [*(p.key_env for p in spec.inference_blocks().values()),
             spec.selector.inference.key_env if spec.selector and spec.selector.inference else None,
             spec.comms.invite_env if spec.comms else None,
             spec.world.token_env if spec.world else None,
             *(s for ts in spec.types.values() for s in ts.secrets)]
    return list(dict.fromkeys(n for n in names if n))


def _job_name(role: str, run_dir: Path) -> str:
    """The run's Slurm job of `role` (one per run: the scripts' --dependency=singleton)."""
    return f"legion-{'ctl' if role == 'controller' else role}-{run_dir.name}"


def _slurm(*argv: str) -> subprocess.CompletedProcess:
    """sbatch/squeue/scancel with the controller's scrubbed environment (no token reaches
    Slurm's accounting); SpecError when the command fails."""
    from legion.controller.slurm import CMD_TIMEOUT, scrubbed_env

    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=CMD_TIMEOUT,
                           check=False, env=scrubbed_env())
    except (OSError, subprocess.SubprocessError) as e:
        raise SpecError([f"{argv[0]}: {type(e).__name__}: {e}"]) from None
    if r.returncode:
        raise SpecError([f"{' '.join(argv)}: exit {r.returncode}: {r.stderr.strip()[:300]}"])
    return r


def _state(name: str) -> str:
    """The state of this user's job `name` while it is pending or running ("RUNNING" when one
    runs), else "": squeue keeps listing ended jobs for a few minutes."""
    from legion.controller.slurm import RUNNING, SCHEDULING

    out = _slurm("squeue", "-h", "-u", getpass.getuser(), "-n", name, "-o", "%T").stdout.split()
    live = [s for s in out if s in SCHEDULING | RUNNING]
    return "RUNNING" if "RUNNING" in live else (live[0] if live else "")


def _scancel(name: str, *signal_only: str) -> None:
    _slurm("scancel", *signal_only, "-u", getpass.getuser(), "-n", name)


def _hf_api(env: Mapping[str, str]):  # tests replace it
    from huggingface_hub import HfApi

    return HfApi(token=env.get("HF_TOKEN") or None)


def up(api: Client, spec: SwarmSpec, spec_file: str, env_files=(), *,
       say: Callable[[str], None] = lambda _: None, hold: bool = False,
       overrides: dict | None = None) -> dict | None:
    """Start what serves `spec` (`legion launch` when no controller answers). `compute: local`:
    `start_local` (the controller starts the world); its run, or None. `slurm`: sbatch the
    run directory's slurm/world.sbatch (when the spec has a world command) and
    slurm/controller.sbatch as jobs legion-world-<run> / legion-ctl-<run>, each unless that job
    is still queued (never a second one). `hf-jobs`: the controller job
    (legion.controller.jobdeploy; LEGION_WHEEL_URL, network group LEGION_NETWORK_GROUP or
    `legion`), unless the group has one. Then wait (UP_WAIT_S; `say` gets a line per check)
    until the controller answers, and the world its /manifest (hosts/world.host), and point
    `api` at the controller. It restores its checkpoint on start. Returns {"jobs": role -> job,
    "url"}. SpecError when it cannot start them or they do not come up. `hold` (Slurm): the
    controller job restores every swarm held (<run dir>/controller.hold; refused when that job
    is already queued: it would start without it)."""
    vals = environment(api, env_files)
    if spec.compute.kind == "local":
        return (start_local(spec, spec_file, env_files, vals, overrides=overrides) if overrides
                else start_local(spec, spec_file, env_files, vals))
    if spec.compute.kind == "slurm":
        return _up_slurm(api, spec, vals, say, hold)
    return _up_hf(api, spec, vals, say)


def _up_slurm(api: Client, spec: SwarmSpec, vals: Mapping[str, str], say, hold=False) -> dict:
    from legion.rundir import run_context

    d = _run_dir(api)
    if d is None:
        raise SpecError(["no controller answers and no run directory to start one from",
                         "`legion init RUN_DIR --from FOLDER`, then `legion --run RUN_DIR launch ...`"])
    # The batch script reads this instead of resolving the source YAML again.
    (d / "hosts" / "bucket_id").write_text(spec.bucket_id + "\n")
    roles = [*(["world"] if spec.world and spec.world.command else []), "controller"]
    jobs = {r: _job_name(r, d) for r in roles}
    if hold:  # controller.sbatch reads it at start and removes it once held
        if _state(jobs["controller"]):
            raise SpecError([(f"--hold: {jobs['controller']} is already queued and would start "
                              "without the hold: `scancel -n` it first")])
        (d / "controller.hold").write_text("legion launch --hold\n")
    for role, name in jobs.items():
        if _state(name):
            continue  # still pending or starting: wait for it
        script = d / "slurm" / f"{role}.sbatch"
        if not script.is_file():
            raise SpecError([f"{script} is missing: run `legion init {d}` (it copies the job scripts)"])
        (d / "hosts" / f"{role}.host").unlink(missing_ok=True)  # an ended job's
        p = SLURM_ROLES[role]
        opts = {"-p": vals.get(f"{p}_PARTITION") or vals.get("SLURM_PARTITION"),
                "--qos": vals.get(f"{p}_QOS"), "-c": vals.get(f"{p}_CPUS"),
                "--mem": vals.get(f"{p}_MEM")}
        extra = ["--no-requeue"] if role == "controller" and vals.get("CTL_NO_REQUEUE") == "1" else []
        _slurm("sbatch", "-J", name, "-o", str(d / "logs" / "%x-%j.out"),
               *extra, *(a for k, v in opts.items() if v for a in (k, v)), str(script), str(d))
        say(f"submitted {name}")
    end = time.monotonic() + UP_WAIT_S
    while True:
        api.env = {**api.env, **run_context(d)[0]}  # the controller's host:port once written
        waiting = [r for r in jobs if not (d / "hosts" / f"{r}.host").is_file()
                   or (r == "controller" and not api.answers())]
        if not waiting:
            return {"jobs": jobs, "url": api.env["LEGION_URL"]}
        if dead := [jobs[r] for r in waiting if not _state(jobs[r])]:
            raise SpecError([f"job {n} ended before it came up: see {d}/logs/{n}-*.out"
                             for n in dead])
        if time.monotonic() >= end:
            raise SpecError([f"{' and '.join(waiting)} not up after {UP_WAIT_S:g} s",
                             f"jobs {', '.join(jobs.values())} still queued: see `squeue`"])
        say(f"waiting for the {' and '.join(waiting)} ({', '.join(jobs.values())})")
        _sleep(JOB_POLL_S)


def _up_hf(api: Client, spec: SwarmSpec, vals: Mapping[str, str], say) -> dict:
    from legion.controller import jobdeploy as jd

    wheel = vals.get("LEGION_WHEEL_URL")
    if not wheel:
        raise SpecError(["no controller answers, and no LEGION_WHEEL_URL to start one with",
                         "publish a wheel (scripts/publish-wheel.sh) or deploy it (docs/deploy-job.md)"])
    try:
        hf = _hf_api(vals)
        ns = spec.namespace or hf.whoami()["name"]
        group = vals.get("LEGION_NETWORK_GROUP") or jd.DEFAULT_GROUP
        if not vals.get("LEGION_NETWORK_GROUP"):  # another run's controller may be in it
            say(f"LEGION_NETWORK_GROUP is unset: network group {group!r}, the default")
        if running := jd._running_controllers(hf, ns, group):
            job = running[0].id  # still starting: wait for it, never two in one group
            say(f"using controller job {job} (group {group})")
        else:
            secrets = jd.collect_secrets(vals, [n for n in _secret_names(spec) if vals.get(n)])
            job = hf.run_job(**jd.run_job_args(
                wheel_url=wheel, group=group, namespace=ns, flavor="cpu-upgrade", timeout="48h",
                state_url=vals.get("LEGION_STATE_URL") or jd.default_state_url(wheel, group),
                job_labels=vals.get("JOB_LABELS", ""), secrets=secrets,
                public_status=vals.get("LEGION_PUBLIC_STATUS") == "1")).id
            say(f"started controller job {job} (group {group})")
    except SystemExit as e:  # collect_secrets: a missing LEGION_TOKEN or HF_TOKEN
        raise SpecError([str(e)]) from None
    except Exception as e:  # noqa: BLE001 - a Hub error or a bad wheel URL: the launch's answer
        raise SpecError([f"controller job: {type(e).__name__}: {e}"]) from None
    url = f"https://{job}--{jd.API_PORT}.hf.jobs"
    api.env = {**api.env, "LEGION_URL": url}
    if (d := _run_dir(api)) is not None:  # `legion --run` finds it
        (d / "hosts" / "controller.host").write_text(url + "\n")
    end = time.monotonic() + UP_WAIT_S
    while not api.answers():
        if time.monotonic() >= end:
            raise SpecError([f"controller job {job} does not answer at {url} after {UP_WAIT_S:g} s"])
        say(f"waiting for controller job {job} (it installs the wheel first)")
        _sleep(JOB_POLL_S)
    return {"jobs": {"controller": job}, "url": url}



class CheckpointError(SpecError):
    """The controller did not acknowledge a checkpoint before teardown."""


def checkpoint(api: Client, swarm: str, *, timeout: float = 70) -> int:
    try:
        files = api.checkpoint(timeout=timeout)["files"]
        if type(files) is not int or files < 0:
            raise ValueError("invalid checkpoint acknowledgement")
        return files
    except (ClientError, ValueError, KeyError, TypeError) as e:
        detail = str(e) if isinstance(e, ClientError) else "invalid checkpoint acknowledgement"
        raise CheckpointError([f"final checkpoint failed: {detail}",
                               "nothing was ended: the controller keeps the only copy of its state",
                               f"fix it, then `legion stop {swarm} --release` again"]) from None


def down(api: Client, swarm: str, spec: dict | None = None, *,
         checkpoint_files: int | None = None) -> dict[str, Any]:
    """End what serves `swarm` once it is released (`legion stop --release`) or deleted (then
    `spec` is the spec it had), in this order:
    1. a final controller checkpoint (POST /checkpoint). When it fails, SpecError and nothing
       is ended: the controller holds the only copy of its state;
    2. the world's clean stop (Slurm: a running legion-world-<run> gets `scancel --signal=TERM
       --batch` and is waited for: the world saves on SIGTERM);
    3. the jobs cancelled (Slurm: by name; HF Jobs: the controller job LEGION_URL names,
       SIGTERM: one more final push, waited for), the host files removed so `launch` waits for
       new ones. An HF job still running after STOP_WAIT_S is a SpecError naming it.
    Returns {"checkpoint": files pushed, "ended": [what]}, or {"kept": why}: a local run (its
    agents' workdirs live only in its run directory), a controller this run has no job for
    (Slurm legion-ctl-<run>, an HF Job URL), or one serving swarms that are not released."""
    spec = spec or api.swarm(swarm)["spec"]
    if kept := _kept(api, swarm, spec):
        return {"kept": kept}
    kind, d = spec["compute"]["kind"], _run_dir(api)
    files = checkpoint(api, swarm) if checkpoint_files is None else checkpoint_files
    ended: list[str] = []
    if kind == "slurm":
        world, ctl, note = _job_name("world", d), _job_name("controller", d), ""
        if (queued := _state(world)) == "RUNNING":  # Slurm signals only a running job
            _scancel(world, "--signal=TERM", "--batch")  # it saves, exits, the job ends
            if not _ends(lambda: _state(world)):
                note = f" (cancelled: running {STOP_WAIT_S:g} s after SIGTERM)"
        for name in (world, ctl):  # a pending world is just cancelled
            if _state(name):
                _scancel(name)
        ended += [*([world + note] if queued else []), ctl]
        for role in SLURM_ROLES:
            (d / "hosts" / f"{role}.host").unlink(missing_ok=True)
    else:
        # the job LEGION_URL names (https://<job>--7860.hf.jobs), not a lookup by network group:
        # that one depends on the shell's LEGION_NETWORK_GROUP and can miss it, or find another
        from legion.controller import jobdeploy as jd

        job = (urlsplit(api.env["LEGION_URL"]).hostname or "").split("--")[0]
        vals = environment(api, api.env_files)
        try:
            hf = _hf_api(vals)
            ns = spec.get("namespace") or hf.whoami()["name"]
            hf.cancel_job(job_id=job, namespace=ns)  # SIGTERM: one more final push
            gone = _ends(lambda: jd.job_stage(hf.inspect_job(job_id=job, namespace=ns))
                         in ("SCHEDULING", "RUNNING"))
        except Exception as e:  # noqa: BLE001 - a Hub error: say so, the checkpoint is pushed
            raise SpecError([f"cancel controller job {job}: {type(e).__name__}: {e}",
                             f"check it: `hf jobs inspect {job}`"]) from None
        if not gone:
            raise SpecError([f"controller job {job} still running after its cancel",
                             f"end it: `hf jobs cancel {job}`"])
        ended.append(f"controller job {job}")
        if d is not None:
            (d / "hosts" / "controller.host").unlink(missing_ok=True)
    return {"checkpoint": files, "ended": ended}


def _kept(api: Client, swarm: str, spec: dict) -> str | None:
    """Why `down` keeps what serves `swarm` (None: it ends it)."""
    kind, d = spec["compute"]["kind"], _run_dir(api)
    if kind == "local":
        return "a local run keeps its controller (`legion stop --delete` ends it)"
    if kind == "hf-jobs":
        ours = (urlsplit(api.env.get("LEGION_URL") or "").hostname or "").endswith(".hf.jobs")
    else:
        ours = d is not None and bool(_state(_job_name("controller", d)))
    if not ours:
        return "no job of this run serves it (Slurm legion-ctl-<run>, an HF Job URL)"
    if others := [s["swarm"] for s in api.swarms() if s["swarm"] != swarm and not s.get("released")]:
        return f"it also serves {', '.join(others)}"
    return None


def _ends(alive: Callable[[], Any]) -> bool:
    """Poll `alive` until it is falsy (True) or STOP_WAIT_S have passed (False)."""
    end = time.monotonic() + STOP_WAIT_S
    while alive():
        if time.monotonic() >= end:
            return False
        _sleep(JOB_POLL_S)
    return True

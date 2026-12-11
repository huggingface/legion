"""A team's shared program as a worker-local Git repository (`resources: {local_repo: ...}`).

The repository is a bare repo on the worker, outside every container, cloned from a prepared
seed whose `main` must be exactly `seed_commit` (the untouched task source, prepared model-free).
Without `seed_repository` and `seed_commit`, `main` starts as one commit of the empty tree
(EMPTY_SEED, the same commit on every run): attaching a task folder then tracks none of its files,
so none shows as deleted, and the team commits the ones the program needs.
Each agent's task folder `workspace` (an absolute container path, e.g. `/app`) is its checkout,
with Git metadata at `/tmp/legion-team-git`, outside the folder (the `local_workspace` tools). The
team's final `main` is its single submission. All agents of a run must be on one worker (the spec
checks it): each worker has its own repository.

The worker can supply durable checkpoint storage. A fresh state restores its bundle, seed
identity and push log before serving Git; a corrupt checkpoint refuses to start. The gateway
checkpoints before acknowledging pushes, and stop retries any changes that were not saved.

Agents reach it only through the worker's gateway (resources.gateway, `/git/repo.git`, Git smart
HTTP). The gateway checks the Trial's token, caps a request body at `upload_max` and runs
`git -c core.hooksPath=<hooks> http-backend` on `repository` with `git_env()` and the agent's name
as `REMOTE_USER`. The host hooks live in a temporary directory no Trial mounts:
- pre-receive accepts only fast-forward updates or creations of `refs/heads/*` (no tags or other
  refs, no deletions, no rewrites; `receive.denyNonFastForwards`, `denyDeletes` and
  `fsckObjects` stay on as well), and refuses a push after which all branches would reach more
  than `quota` bytes (every version of every file, uncompressed). It checks under a lock,
  recounting whenever the refs changed since the last count, and reserves what it admits until
  post-receive, so concurrent pushes cannot overshoot together. It refuses a `main` whose
  program.tar would pass `export_max` (an upper bound from `ls-tree`, exact for plain files), and
  a push after which there could be more than BRANCHES branches (new branches are reserved like
  bytes). It also removes what pushes killed mid-way left: quarantine directories and branch ref
  locks older than 3 minutes.
- post-receive logs one JSON line per push: the agent (`REMOTE_USER`) and the refs it changed.
  Refused pushes are logged by pre-receive. Ref updates are compare-and-swap, so of two racing
  pushes from the same base only the first lands; the other is refused by Git after the hooks
  ran, and is not logged.

Export, in one consistent cut (no admitted push in progress): `repository.bundle` (all refs),
`repository.json` (refs, the recorded initial commit, the push log), `program.tar` (main's tree:
`info/attributes` turns off every attribute `git archive` applies, so it holds exactly the
tree's blobs) and `commit.json`. A `program.tar` that would pass `export_max` bytes (tar headers
and padding count) is not kept, and commit.json says `"export": "too_large"`; pre-receive keeps
`main` below that. Needs host Git 2.39.1+ (CVE-2022-23521 in attribute parsing).
"""

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from legion.harbor.results import write_json

log = logging.getLogger(__name__)

GIT_DIR_TARGET = "/tmp/legion-team-git"
GIT_TIMEOUT = 120  # s for one host Git process (the gateway's http-backend call too)
RESERVE_S = GIT_TIMEOUT + 60  # an admitted push's reservation outlives its receive-pack
STALE_S = 180  # a killed push's leftovers: the gateway ends every call at GIT_TIMEOUT
GIT_MIN = (2, 39, 1)
MIB = 1 << 20
BRANCHES = 1000  # refs/heads/* the repository may hold
# Each hook runs this module (host-only, as is the hooks directory) with the state and limits.
HOOK = "#!/bin/sh\nexec {python} -I {module} {hook} {state} {quota} {export_max}\n"
# git archive applies these from the tree's .gitattributes; info/attributes overrides them all
ATTRIBUTES = "* -export-ignore -export-subst -text !eol -ident !working-tree-encoding -filter\n"
QUARANTINE = ("GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_QUARANTINE_PATH")
# main's first commit without a prepared seed: the empty tree, by a fixed author at a fixed time
EMPTY_SEED = ("tree {tree}\nauthor legion <legion@legion.invalid> 946684800 +0000\n"
              "committer legion <legion@legion.invalid> 946684800 +0000\n\nEmpty seed\n")


class CheckpointRunMismatch(RuntimeError):
    """A readable checkpoint belongs to another run, rather than being corrupt."""


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # host path of a prepared seed repository and the exact commit its main must hold; both
    # omitted, main starts as one empty-tree commit (EMPTY_SEED)
    seed_repository: str | None = None
    seed_commit: str | None = None
    workspace: str  # absolute container path of each agent's task folder
    quota: int = Field(128 * MIB, gt=0)  # bytes all branches may reach, history included
    export_max: int = Field(64 * MIB, gt=0)  # bytes of program.tar (main's tree)
    upload_max: int = Field(20 * MIB, gt=0)  # one request's body (receive.maxInputSize too)

    @field_validator("seed_commit")
    @classmethod
    def _sha(cls, value):
        if value is not None and (len(value) not in (40, 64)
                                  or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("seed_commit must be a full lowercase commit SHA")
        return value

    @model_validator(mode="after")
    def _seed(self):
        if (self.seed_repository is None) != (self.seed_commit is None):
            raise ValueError("set seed_repository and seed_commit together, or neither (main "
                             "then starts as one empty commit)")
        return self

    @field_validator("workspace")
    @classmethod
    def _folder(cls, value):
        path = PurePosixPath(value)
        if not path.is_absolute() or ".." in path.parts or path == PurePosixPath("/"):
            raise ValueError("workspace must be an absolute container directory below /")
        team_git = PurePosixPath(GIT_DIR_TARGET)
        if team_git.is_relative_to(path) or path.is_relative_to(team_git):
            # its config holds the Trial's token: a shell `git add -A` would commit it
            raise ValueError(f"workspace must not contain or be inside {GIT_DIR_TARGET}, the "
                             "team checkout's Git directory")
        return value


def _git_env(extra=None):
    # No host Git config, credentials, object alternates or hooks.
    return {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
            "GIT_NO_REPLACE_OBJECTS": "1", **(extra or {})}


def git(repository, *arguments, env=None, check=True, deadline=None, **kwargs):
    remaining = GIT_TIMEOUT if deadline is None else deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("local_repo Git deadline exceeded")
    kwargs.setdefault("timeout", min(GIT_TIMEOUT, remaining))
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(repository),
                           *arguments], env=_git_env(env), check=check, capture_output=True,
                          **kwargs)


def refs(repository):
    out = git(repository, "for-each-ref", "--format=%(refname) %(objectname)", text=True).stdout
    return dict(line.split(" ", 1) for line in out.splitlines() if line)


def size(repository, *revs, env=None, deadline=None):
    """Uncompressed bytes of every object reachable from `revs` (rev-list arguments)."""
    names = git(repository, "rev-list", "--objects", "--no-object-names", *revs, env=env,
                deadline=deadline).stdout
    sizes = git(repository, "cat-file", "--batch-check=%(objectsize)", input=names,
                env=env, deadline=deadline).stdout if names else b""
    return sum(map(int, sizes.split()))


def _blocks(n):
    return -(-n // 512) * 512


def tar_bound(repository, rev, env=None):
    """Bytes of `git archive --format=tar <rev>^{tree}`, from its entries: exact for files and
    directories with short names, above it for symlinks and long names (pax headers)."""
    out = git(repository, "ls-tree", "-r", "-t", "-l", "-z", rev, env=env).stdout
    total = 0
    for entry in filter(None, out.split(b"\0")):
        meta, path = entry.split(b"\t", 1)
        mode, kind, _, size = meta.split()
        size = 0 if size == b"-" else int(size)
        total += 512 + (0 if mode == b"120000" else _blocks(size))
        for long in (len(path) + (kind != b"blob"), size if mode == b"120000" else 0):
            if long > 100:
                total += 512 + _blocks(long + 32)
    return -(-(total + 1024) // 10240) * 10240  # end blocks, in 10 KiB records


@contextmanager
def _locked(state, deadline=None):
    with (state / "push.lock").open("a") as lock:
        if deadline is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("local_repo push lock deadline exceeded") from None
                    time.sleep(0.02)
        yield


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:  # an unreaped receive-pack (the worker may be PID 1, which reaps nothing) is dead
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return True


def _usage(state, deadline=None):
    """The quota state (call under the lock): the bytes the current refs reach (recounted
    whenever the refs differ from the last count, so a push whose post-receive never ran is
    counted too), and the bytes and new branches reserved by admitted pushes whose
    post-receive has not run: {pid: (bytes, admitted at, branches)}."""
    usage = json.loads((state / "quota.json").read_text())
    usage["pending"] = {pid: (extra, at, branches)
                        for pid, (extra, at, branches) in usage["pending"].items()
                        if time.time() - at < RESERVE_S and _alive(int(pid))}
    repository = state / "repo.git"
    current = git(repository, "for-each-ref", "--format=%(refname) %(objectname)",
                  deadline=deadline).stdout
    if usage.get("refs") != (digest := hashlib.sha256(current).hexdigest()):
        usage.update(refs=digest, total=size(repository, "--all", deadline=deadline))
    return usage


def _sweep(repository):
    """Remove what pushes killed mid-way left (call under the lock): quarantine directories and
    branch ref locks older than STALE_S. The current push's own quarantine is fresh."""
    cutoff = time.time() - STALE_S
    for path in (repository / "objects").glob("tmp_objdir-*"):
        if path.is_dir() and not path.is_symlink() and path.lstat().st_mtime < cutoff:
            shutil.rmtree(path, ignore_errors=True)
    for path in (repository / "refs" / "heads").rglob("*.lock"):
        if path.lstat().st_mtime < cutoff:
            path.unlink(missing_ok=True)


def _log(state, entry):
    with (state / "pushes.jsonl").open("a") as log:
        log.write(json.dumps({"at": datetime.now(UTC).isoformat(), **entry}) + "\n")


def _zero(sha):
    return not sha.strip("0")


def hook(name, state, quota, export_max):
    """pre-receive or post-receive, run by receive-pack with its ref updates on stdin."""
    repository = state / "repo.git"
    env = {k: os.environ[k] for k in QUARANTINE if k in os.environ}  # a push's new objects
    updates = [line.split() for line in sys.stdin.read().splitlines() if line.strip()]
    changed = {ref: [None if _zero(old) else old, None if _zero(new) else new]
               for old, new, ref in updates}
    agent = os.environ.get("REMOTE_USER")
    pid = str(os.getppid())  # receive-pack: both hooks of one push share it
    with _locked(state):
        usage = _usage(state)
        if name == "post-receive":
            usage["pending"].pop(pid, None)
            write_json(state / "quota.json", usage)
            _log(state, {"agent": agent, "accepted": True, "changed": changed})
            return 0
        _sweep(repository)
        denied = []
        for old, new, ref in updates:
            if not ref.startswith("refs/heads/") or ref == "refs/heads/":
                denied.append(f"{ref}: only branches (refs/heads/<name>) can be pushed")
            elif _zero(new):
                denied.append(f"{ref}: deleting branches is not allowed")
            elif not _zero(old) and git(repository, "merge-base", "--is-ancestor", old, new,
                                        env=env, check=False).returncode:
                denied.append(f"{ref}: only fast-forward updates are accepted: fetch, merge "
                              "and push again")
            elif ref == "refs/heads/main" and (tar := tar_bound(repository, new, env)) > export_max:
                denied.append(f"{ref}: its files would make a program.tar of {tar} bytes, over "
                              f"the export limit of {export_max}, so main could not be "
                              "submitted: remove large or generated files and push again")
        created = sum(map(_zero, (old for old, _, _ in updates)))
        reserved = sum(b for _, _, b in usage["pending"].values())  # admitted, not yet landed
        if created and len(refs(repository)) + reserved + created > BRANCHES:
            denied.append(f"the repository would hold more than {BRANCHES} branches: push to "
                          "existing branches instead")
        if not denied:
            extra = size(repository, *(new for _, new, _ in updates), "--not", "--all", env=env)
            total = usage["total"] + sum(e for e, _, _ in usage["pending"].values()) + extra
            if total > quota:
                denied.append(f"the repository would reach {total} bytes (all versions of all "
                              f"files, uncompressed), over its quota of {quota}: remove large or "
                              "generated files from these commits (history counts) and push again")
            else:
                usage["pending"][pid] = (extra, time.time(), created)
                write_json(state / "quota.json", usage)
        if denied:
            _log(state, {"agent": agent, "accepted": False, "refused": denied,
                         "changed": changed})
        for message in denied:
            print("local_repo policy: " + message, file=sys.stderr)
        return 1 if denied else 0


def empty_seed(repository, write=False):
    """The EMPTY_SEED commit in `repository`'s hash format; `write` stores it and its tree."""
    def put(kind, data):
        return git(repository, "hash-object", "-t", kind, *(["-w"] if write else []), "--stdin",
                   input=data).stdout.decode().strip()
    return put("commit", EMPTY_SEED.format(tree=put("tree", b"")).encode())


def _check_git():
    out = subprocess.run(["git", "--version"], env=_git_env(), capture_output=True, text=True,
                         check=True).stdout
    found = re.match(r"git version (\d+)\.(\d+)\.(\d+)", out)
    if found is None or tuple(map(int, found.groups())) < GIT_MIN:
        raise RuntimeError(f"local_repo needs host Git {'.'.join(map(str, GIT_MIN))} or newer "
                           f"(CVE-2022-23521), found: {out.strip()}")


class Resource:
    stop_timeout_seconds = GIT_TIMEOUT + 5

    def __init__(self, options, *, state_dir, agents, secrets):
        self.options = Options.model_validate(options or {})
        self.state_dir = Path(state_dir)
        # for the gateway's /git route (provider.git)
        self.repository = self.state_dir / "repo.git"
        self.hooks = None  # the host-only hooks directory, from start()
        self.upload_max = self.options.upload_max
        self.seed_commit = self.options.seed_commit  # main's first commit (the empty seed: start())
        self.metadata = {"branch": "main", "mode": "shared_workspace",
                         "workspace": self.options.workspace,
                         "seed_commit": self.seed_commit}
        self.directory = self.lock = None
        self.checkpoint_store = None  # worker-supplied durable storage; no public config change
        self.started = False
        self._checkpointed = None
        self._checkpoint_lock = asyncio.Lock()
        self._generation = 0
        self._restored = False

    @staticmethod
    def git_env(extra=None):
        return _git_env(extra)

    async def start(self):
        self._restored = False
        self._checkpointed = None
        _check_git()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = (self.state_dir / "server.lock").open("a+b")  # one worker per state
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await asyncio.to_thread(self._sweep_scratch)
            if self.checkpoint_store is not None:
                await self._restore_checkpoint()
            await asyncio.to_thread(self._init_repository)
            self.directory = tempfile.TemporaryDirectory(prefix="legion-local-repo-")
            hooks = Path(self.directory.name) / "hooks"  # host-only: no Trial mounts it
            hooks.mkdir()
            for name in ("pre-receive", "post-receive"):
                (hooks / name).write_text(HOOK.format(
                    python=shlex.quote(sys.executable), module=shlex.quote(__file__), hook=name,
                    state=shlex.quote(str(self.state_dir)), quota=self.options.quota,
                    export_max=self.options.export_max))
                (hooks / name).chmod(0o755)
            self.hooks = str(hooks)
            self.started = True
            await self.checkpoint()  # the seed is recoverable even before the first push
        except BaseException:
            self.started = False
            await self.stop()
            raise

    def _init_repository(self):
        # The marker is written after main points at the seed. An interrupted first start
        # without it is rebuilt safely: nothing was served or pushed.
        initial = self.state_dir / "initial.json"
        if (not self._restored and initial.is_file() and self.checkpoint_store is not None
                and json.loads(initial.read_text()).get("run_identity") != self.checkpoint_store.identity):
            saved = Path(tempfile.mkdtemp(prefix="discarded-", dir=self.state_dir))
            for name in ("repo.git", "initial.json", "pushes.jsonl", "quota.json"):
                source = self.state_dir / name
                if source.exists():
                    source.replace(saved / name)
            log.warning("Moved local_repo state from another run to %s; no durable checkpoint exists",
                        saved)
        reused = initial.is_file()
        if not reused:
            shutil.rmtree(self.repository, ignore_errors=True)
            if self.options.seed_repository is None:
                git(self.state_dir, "init", "--quiet", "--bare", "--initial-branch", "main",
                    self.repository.name)
                commit = empty_seed(self.repository, write=True)
                git(self.repository, "update-ref", "refs/heads/main", commit)
            else:
                seed = Path(self.options.seed_repository).resolve(strict=True)
                git(self.state_dir, "clone", "--quiet", "--bare", "--no-hardlinks",
                    "--single-branch", "--branch", "main", "--", str(seed), str(self.repository))
                git(self.repository, "remote", "remove", "origin")  # no path back to the seed
                commit = git(self.repository, "rev-parse", "--verify", "refs/heads/main^{commit}",
                             text=True).stdout.strip()
                if commit != self.seed_commit:
                    raise ValueError(f"Seed main is {commit}, not the prepared seed_commit "
                                     f"{self.seed_commit}")
            try:
                git(self.repository, "fsck", "--full", timeout=GIT_TIMEOUT)
            except subprocess.CalledProcessError as exc:
                detail = exc.stderr.decode(errors="replace").strip()
                raise ValueError(f"local_repo seed failed Git validation: {detail}") from exc
            write_json(initial, {"initial_commit": commit, "run_identity":
                                 self.checkpoint_store.identity if self.checkpoint_store else None})
        if self.seed_commit is None:
            self.seed_commit = empty_seed(self.repository)
        recorded = json.loads(initial.read_text())["initial_commit"]
        if recorded != self.seed_commit:  # a reused state from another seed: never reset
            raise ValueError(f"State directory holds a repository started at {recorded}, "
                             f"not seed_commit {self.seed_commit}")
        for key, value in (("receive.denyNonFastForwards", "true"),
                           ("receive.denyDeletes", "true"), ("receive.fsckObjects", "true"),
                           ("receive.maxInputSize", str(self.options.upload_max)),
                           ("http.getanyfile", "false")):
            git(self.repository, "config", key, value)
        # program.tar is exactly main's tree, whatever .gitattributes the tree holds
        (self.repository / "info").mkdir(exist_ok=True)
        (self.repository / "info" / "attributes").write_text(ATTRIBUTES)
        with _locked(self.state_dir):  # no push in flight survives a restart
            write_json(self.state_dir / "quota.json", {"pending": {}})
            usage = _usage(self.state_dir)
            write_json(self.state_dir / "quota.json", usage)
        if usage["total"] > self.options.quota:
            raise ValueError(f"The repository holds {usage['total']} bytes, over "
                             f"local_repo.quota {self.options.quota}")
        program = tar_bound(self.repository, "refs/heads/main")  # as pre-receive counts it
        if program > self.options.export_max:  # every publish would be refused
            raise ValueError(f"main's program.tar would be {program} bytes, over "
                             f"local_repo.export_max {self.options.export_max}: raise export_max "
                             "or prepare a smaller seed")
        if self._restored:
            pushes = self.state_dir / "pushes.jsonl"
            self._checkpointed = (usage["refs"], pushes.stat().st_size if pushes.exists() else 0)
            self.checkpoint_store.generation = self._generation
        self.metadata.update(reused_repository=reused, initial_commit=recorded,
                             seed_commit=self.seed_commit)

    def _sweep_scratch(self):
        # Called under server.lock before creating this start's own temporary directories.
        cutoff = time.time() - 2 * GIT_TIMEOUT
        for folder in self.state_dir.glob("tmp*"):
            try:
                if (folder.is_dir() and not folder.is_symlink()
                        and folder.stat().st_mtime < cutoff):
                    shutil.rmtree(folder)
            except FileNotFoundError:
                pass
            except OSError as exc:
                log.warning("Cannot remove stale local_repo scratch %s: %s", folder, exc)

    async def _restore_checkpoint(self):
        # Durable state is authoritative even when a slot returns to an earlier node.
        # Validate the entire staged copy before replacing any live local files.
        with tempfile.TemporaryDirectory(dir=self.state_dir) as tmp:
            folder = Path(tmp)
            snapshot = folder / "checkpoint.tar"
            deadline = time.monotonic() + GIT_TIMEOUT
            if not await self.checkpoint_store.transfer("load", snapshot, deadline=deadline):
                return
            await asyncio.to_thread(self._install_checkpoint, folder, deadline)

    def _install_checkpoint(self, folder, deadline):
        try:
            with tarfile.open(folder / "checkpoint.tar") as archive:
                for name in ("repository.bundle", "initial.json", "pushes.jsonl", "checkpoint.json"):
                    member = archive.getmember(name)
                    if not member.isfile():
                        raise ValueError(f"checkpoint member {name} is not a file")
                    with archive.extractfile(member) as source, (folder / name).open("wb") as out:
                        shutil.copyfileobj(source, out)
            manifest = json.loads((folder / "checkpoint.json").read_text())
            if (manifest.get("version") != 1 or not isinstance(manifest["generation"], int)
                    or manifest["generation"] < 0):
                raise ValueError("unsupported checkpoint version or generation")
            if manifest["run_identity"] != self.checkpoint_store.identity:
                raise CheckpointRunMismatch(
                    f"local_repo checkpoint belongs to another run: {self.checkpoint_store.location}. "
                    "To resume, restore the original controller state and LEGION_RUN_ID. "
                    "For a fresh run use a new run directory/bucket prefix, or retire workers, "
                    "back up and remove only this checkpoint.")
            marker = json.loads((folder / "initial.json").read_text())
            if marker.get("run_identity") != manifest["run_identity"]:
                raise ValueError("checkpoint marker and manifest run identities differ")
            recorded = marker["initial_commit"]
            for line in (folder / "pushes.jsonl").read_text().splitlines():
                json.loads(line)
            restored = folder / "repo.git"
            git(folder, "clone", "--quiet", "--mirror", str(folder / "repository.bundle"),
                str(restored), deadline=deadline)
            expected = self.options.seed_commit or empty_seed(restored)
            if recorded != expected:
                raise ValueError("checkpoint seed does not match local_repo.seed_commit")
            git(restored, "remote", "remove", "origin", deadline=deadline)
            git(restored, "fsck", "--full",
                deadline=deadline)
            git(restored, "rev-parse", "--verify", "refs/heads/main^{commit}", deadline=deadline)
            git(restored, "symbolic-ref", "HEAD", "refs/heads/main", deadline=deadline)
            self._generation = int(manifest["generation"])
        except CheckpointRunMismatch:
            raise
        except Exception as exc:
            detail = (exc.stderr.decode(errors="replace").strip()
                      if isinstance(exc, subprocess.CalledProcessError) else str(exc))
            raise RuntimeError(f"local_repo checkpoint is corrupt or incompatible; refusing to "
                               f"reseed ({detail})") from exc
        shutil.rmtree(self.repository, ignore_errors=True)
        restored.rename(self.repository)
        shutil.copyfile(folder / "pushes.jsonl", self.state_dir / "pushes.jsonl")
        (folder / "initial.json").replace(self.state_dir / "initial.json")
        self._restored = True

    async def checkpoint(self, *, deadline=None):
        """Cut under the push lock, then publish without blocking hooks or exports on I/O."""
        if self.checkpoint_store is None or not self.started:
            return
        deadline = deadline or time.monotonic() + GIT_TIMEOUT
        async with asyncio.timeout_at(deadline):
            async with self._checkpoint_lock:
                with tempfile.TemporaryDirectory(dir=self.state_dir) as tmp:
                    folder = Path(tmp)
                    cut = await asyncio.to_thread(self._checkpoint_cut, folder, deadline)
                    if cut is not None:
                        fingerprint, generation = cut
                        await self.checkpoint_store.publish(folder / "checkpoint.tar", generation,
                                                            deadline=deadline)
                        self._checkpointed = fingerprint

    def _checkpoint_cut(self, folder, deadline):
        while time.monotonic() < deadline:
            with _locked(self.state_dir, deadline):
                usage = _usage(self.state_dir, deadline)
                if not usage["pending"]:
                    pushes = self.state_dir / "pushes.jsonl"
                    fingerprint = (usage["refs"], pushes.stat().st_size if pushes.exists() else 0)
                    if fingerprint == self._checkpointed:
                        return None
                    bundle = folder / "repository.bundle"
                    git(self.repository, "bundle", "create", str(bundle), "--all",
                        deadline=deadline)
                    git(self.repository, "bundle", "verify", str(bundle),
                        deadline=deadline)
                    if not pushes.exists():
                        pushes = folder / "pushes.jsonl"
                        pushes.touch()
                    self._generation += 1
                    write_json(folder / "checkpoint.json", {
                        "version": 1, "run_identity": self.checkpoint_store.identity,
                        "generation": self._generation})
                    with tarfile.open(folder / "checkpoint.tar", "w") as archive:
                        for path in (bundle, self.state_dir / "initial.json", pushes,
                                     folder / "checkpoint.json"):
                            archive.add(path, arcname=path.name, recursive=False)
                    return fingerprint, self._generation
            time.sleep(0.02)
        raise TimeoutError("local_repo snapshot deadline exceeded")

    def bind(self, name):
        return {
            "env": {  # the gateway adds LEGION_LOCAL_REPO_URL and LEGION_LOCAL_REPO_TOKEN
                "LEGION_LOCAL_REPO_WORKSPACE": self.options.workspace,
                "LEGION_LOCAL_REPO_SEED": self.seed_commit,
                # only the local_workspace tools use it: exporting GIT_DIR/GIT_WORK_TREE
                # agent-wide would redirect every other `git`, the task's own tests' too
                "LEGION_LOCAL_REPO_GIT_DIR": GIT_DIR_TARGET,
                "LEGION_LOCAL_REPO_AGENT": name,  # commit authors in the checkout
            },
            "metadata": {**self.metadata, "agent": name},
        }

    async def wait(self):
        await asyncio.Event().wait()

    async def export(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if not (self.state_dir / "quota.json").is_file():
            write_json(directory / "repository.json", {**self.metadata, "started": False})
            return {"metadata": "repository.json"}

        def cut():  # no admitted push between its pre-receive and post-receive
            while True:
                with _locked(self.state_dir):
                    if not _usage(self.state_dir)["pending"]:
                        return self._snapshot(directory)
                time.sleep(0.2)

        files = await asyncio.to_thread(cut)
        return {"repository": "repository.bundle", "metadata": "repository.json",
                "submission": "commit.json", **files}

    def _snapshot(self, directory):
        current = refs(self.repository)
        main = current["refs/heads/main"]
        git(self.repository, "bundle", "create", str(directory / "repository.bundle"), "--all")
        submission = {"commit": main, "branch": "main", "workspace": self.options.workspace,
                      "seed_commit": self.seed_commit}
        written = self._archive(main + "^{tree}", directory / "program.tar")
        if written is None:
            submission.update(export="too_large", export_max=self.options.export_max)
            files = {}
        else:
            submission.update(export="ok", program_bytes=written)
            files = {"program": "program.tar"}
        write_json(directory / "commit.json", submission)
        log = self.state_dir / "pushes.jsonl"
        pushes = ([json.loads(line) for line in log.read_text().splitlines()]
                  if log.is_file() else [])
        write_json(directory / "repository.json", {**self.metadata, "refs": current, "main": main,
                                                   "pushes": pushes})
        return files

    def _archive(self, tree, program):
        """`tree` as program.tar and its size, or None past export_max bytes of tar (headers and
        padding count): stopped there, nothing kept. The tree, not the commit: a commit archive
        starts with a pax comment header, and the archive of an empty tree is then not a
        readable tar (the commit is in commit.json)."""
        process = subprocess.Popen(
            ["git", "-c", "core.hooksPath=/dev/null", "-C", str(self.repository), "archive",
             "--format=tar", tree], env=_git_env(), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        written, limit = 0, self.options.export_max
        try:
            with program.open("wb") as out:
                while written <= limit and (chunk := process.stdout.read(1 << 20)):
                    written += len(chunk)
                    out.write(chunk)
        finally:
            if written > limit:
                process.kill()
            process.stdout.close()
            code = process.wait()
        if written > limit:
            program.unlink()
            return None
        if code:
            raise subprocess.CalledProcessError(code, "git archive")
        return written

    async def stop(self):
        try:
            if self.checkpoint_store is None or self.checkpoint_store.writable:
                await self.checkpoint()
        finally:
            self.started = False
            self._stop()

    def _stop(self):
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
        if self.lock is not None:
            self.lock.close()
            self.lock = None


if __name__ == "__main__":  # a hook (HOOK)
    sys.exit(hook(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])))

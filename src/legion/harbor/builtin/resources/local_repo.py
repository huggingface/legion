"""A worker-local Git repository where a team's agents exchange code (`resources: {local_repo: {}}`).

The repository is a bare repo on the worker, outside every container. It starts with one commit on
`main` holding a README and knows nothing about the task: no task seed, no workspace mapping, no
freeze and no grading. Each agent's Trial still submits its own workspace to the task's verifier;
the repository is only a place to push and fetch commits.

Access is a Unix socket per agent, bind-mounted read-only into that agent's container with a
small SSH-style transport (`local_repo_transport.py`, run by Git as `GIT_SSH_COMMAND`). The
socket a request arrives on identifies the agent; nothing in the container can reach the bare
repository directly. Pushes are serialized, and a trusted pre-receive hook on the worker (in a
host-only directory, never taken from pushed content) accepts only fast-forward updates or creations
of `refs/heads/*`: no tags or other refs, no deletions, no rewrites. Git's `receive.denyNonFastForwards`,
`receive.denyDeletes` and `receive.fsckObjects` stay on as well. A host Git process is killed after
120 s. Every accepted or refused push is logged with the agent and the refs it changed.

An agent sees:
    LEGION_LOCAL_REPO_URL     ssh://legion-local-repo/repo.git   (`git clone "$LEGION_LOCAL_REPO_URL"`)
    LEGION_LOCAL_REPO_SOCKET  /run/legion-local-repo.sock         (its own socket)
    GIT_SSH_COMMAND           python3 /run/legion-local-repo-transport.py
    GIT_SSH_VARIANT           ssh
    LEGION_LOCAL_REPO_AGENT   <agent>   (the actor label for commit identity in the collaboration checkout)
The resource sets no Git identity or config in the container; the `local_repo` tools set
user.name/user.email locally in the collaboration checkout they create. No variable name contains a
word Harbor treats as secret (KEY, SECRET, TOKEN, PASSWORD, CREDENTIAL, AUTH): Harbor would redact
such a variable's value everywhere in exported Trial files, so GIT_AUTHOR_* and GIT_CONFIG_KEY_n are
not used.

Requires the `podman` or `docker` backend (bind mounts; HF Sandboxes and E2B have none) and Python
3.9+ in the task image for the transport. `prepare_agent` installs `git` when the image lacks it.
Export: `repository.bundle` (all refs) and `repository.json` (refs, the recorded initial commit, push log),
taken in one cut under the push lock.
"""

import asyncio
import fcntl
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from legion.harbor.results import write_json

URL = "ssh://legion-local-repo/repo.git"
GIT_TIMEOUT = 120  # s for one host upload-pack/receive-pack; a stalled push cannot hold the lock
PRE_RECEIVE = r"""#!{python} -I
# Trusted push policy (host-only; agents never see or change it): branches only, fast-forward only.
import subprocess, sys
ZERO = "0" * 40
denied = []
for line in sys.stdin:
    old, new, ref = line.split()
    if not ref.startswith("refs/heads/") or ref == "refs/heads/":
        denied.append(f"{{ref}}: only branches (refs/heads/<name>) can be pushed")
    elif new == ZERO:
        denied.append(f"{{ref}}: deleting branches is not allowed")
    elif old != ZERO and subprocess.run(["git", "merge-base", "--is-ancestor", old, new]).returncode:
        denied.append(f"{{ref}}: only fast-forward updates are accepted: fetch, merge and push again")
for message in denied:
    print("local_repo policy: " + message, file=sys.stderr)
sys.exit(1 if denied else 0)
"""
SOCKET_TARGET = "/run/legion-local-repo.sock"
TRANSPORT = Path(__file__).with_name("local_repo_transport.py")
TRANSPORT_TARGET = "/run/legion-local-repo-transport.py"
README = """# Team code exchange

A Git repository shared by the agents on this worker. It is not your task workspace and is not
graded: your own workspace is what the task's verifier checks. Clone or fetch it to see
teammates' commits; push your own on a branch, or fast-forward `main`. Force pushes and branch
deletions are refused.
"""
# Fixed so the initial commit is the same on every worker and in every run.
INITIAL_ENV = {"GIT_AUTHOR_NAME": "legion", "GIT_AUTHOR_EMAIL": "legion@legion.invalid",
               "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00", "GIT_COMMITTER_NAME": "legion",
               "GIT_COMMITTER_EMAIL": "legion@legion.invalid",
               "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00"}


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


def _git_env(extra=None):
    # No host Git config, credentials, object alternates or hooks.
    return {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
            "GIT_NO_REPLACE_OBJECTS": "1", **(extra or {})}


def git(repository, *arguments, env=None, **kwargs):
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(repository), *arguments],
                          env=_git_env(env), check=True, capture_output=True, **kwargs)


def refs(repository):
    out = git(repository, "for-each-ref", "--format=%(refname) %(objectname)", text=True).stdout
    return dict(line.split(" ", 1) for line in out.splitlines() if line)


class Shared:
    """State every agent's socket shares: one push lock, live clients, the push log."""

    def __init__(self, repository, log, hooks):
        self.repository, self.log, self.hooks = repository, log, hooks
        self.push_lock, self.state_lock = threading.Lock(), threading.Lock()
        self.stopping = False
        self.processes, self.connections = set(), set()


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, address, agent, shared):
        self.agent, self.shared = agent, shared
        super().__init__(address, Request)


class Request(socketserver.BaseRequestHandler):
    def handle(self):
        shared = self.server.shared
        with shared.state_lock:
            shared.connections.add(self.request)
        try:
            header = bytearray()
            self.request.settimeout(10)  # only the one-line routing header
            while len(header) < 16 and not header.endswith(b"\n"):
                byte = self.request.recv(1)
                if not byte:
                    return
                header.extend(byte)
            self.request.settimeout(None)
            if header == b"upload\n":
                self.run("upload-pack")
            elif header == b"receive\n":
                with shared.push_lock:  # one push at a time; the log sees each push's ref changes
                    before = refs(shared.repository)
                    code = self.run("receive-pack")
                    after = refs(shared.repository)
                    changed = {r: [before.get(r), after.get(r)] for r in sorted(before.keys() | after.keys())
                               if before.get(r) != after.get(r)}
                    entry = {"at": datetime.now(UTC).isoformat(), "agent": self.server.agent,
                             "exit_code": code, "changed": changed}
                    with shared.log.open("a") as log:
                        log.write(json.dumps(entry) + "\n")
        except (OSError, subprocess.SubprocessError):
            pass  # Git reports a broken or refused transport to the agent
        finally:
            with shared.state_lock:
                shared.connections.discard(self.request)

    def run(self, operation):
        shared = self.server.shared
        hooks = shared.hooks if operation == "receive-pack" else "/dev/null"
        with (shared.repository.parent / "transport.log").open("ab") as errors:
            with shared.state_lock:
                if shared.stopping:
                    return None
                process = subprocess.Popen(
                    ["git", "-c", f"core.hooksPath={hooks}", operation, str(shared.repository)],
                    stdin=self.request, stdout=self.request, stderr=errors, env=_git_env())
                shared.processes.add(process)
            try:
                return process.wait(timeout=GIT_TIMEOUT)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                try:
                    self.request.shutdown(2)
                except OSError:
                    pass
                return "timeout"
            finally:
                with shared.state_lock:
                    shared.processes.discard(process)


class Resource:
    def __init__(self, options, *, state_dir, agents, secrets):
        Options.model_validate(options or {})
        self.state_dir = Path(state_dir)
        self.repository = self.state_dir / "repo.git"
        self.log = self.state_dir / "pushes.jsonl"
        self.agents = list(agents)
        self.metadata = {"url": URL, "branch": "main"}
        self.shared = None
        self.servers, self.threads = {}, {}
        self.directory = None
        self.lock = None

    async def start(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = (self.state_dir / "server.lock").open("a+b")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await asyncio.to_thread(self._init_repository)
            self.directory = tempfile.TemporaryDirectory(prefix="legion-local-repo-")
            hooks = Path(self.directory.name) / "hooks"  # host-only: no Trial mounts this directory
            hooks.mkdir()
            (hooks / "pre-receive").write_text(PRE_RECEIVE.format(python=sys.executable))
            (hooks / "pre-receive").chmod(0o755)
            self.shared = Shared(self.repository, self.log, str(hooks))
            for name in self.agents:
                self._serve(name)
        except BaseException:
            await self.stop()
            raise

    def _init_repository(self):
        # Initialized means initial.json exists: it is written before main points anywhere, so a first start
        # that stopped half-way (no socket served yet, nothing pushed) is simply rebuilt.
        initial = self.state_dir / "initial.json"
        reused = initial.is_file()
        if not reused:
            shutil.rmtree(self.repository, ignore_errors=True)
            git(self.state_dir, "init", "--quiet", "--bare", "--initial-branch=main", str(self.repository))
            blob = git(self.repository, "hash-object", "-w", "--stdin", input=README, text=True).stdout.strip()
            tree = git(self.repository, "mktree", input=f"100644 blob {blob}\tREADME.md\n", text=True).stdout.strip()
            commit = git(self.repository, "commit-tree", tree, "-m", "Start the team code exchange",
                         env=INITIAL_ENV, text=True).stdout.strip()
            temporary = initial.with_suffix(".tmp")
            temporary.write_text(json.dumps({"initial_commit": commit}) + "\n")
            temporary.replace(initial)
            git(self.repository, "update-ref", "refs/heads/main", commit)
        for key, value in (("receive.denyNonFastForwards", "true"), ("receive.denyDeletes", "true"),
                           ("receive.fsckObjects", "true")):
            git(self.repository, "config", key, value)
        # The recorded first commit, not a root of main: merging imported history can add other roots.
        self.metadata.update(reused_repository=reused,
                             initial_commit=json.loads(initial.read_text())["initial_commit"])

    def _serve(self, name):
        if name in self.servers:
            return
        path = Path(self.directory.name) / "agents" / name / "git.sock"
        path.parent.mkdir(parents=True, exist_ok=True)  # one directory per agent: a Trial mounts only its own socket
        path.unlink(missing_ok=True)  # an agent re-added after remove() gets a fresh socket
        server = Server(str(path), name, self.shared)
        path.chmod(0o666)  # container UIDs differ; only this exact socket is mounted into the Trial
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers[name], self.threads[name] = server, thread

    async def add(self, names):
        """Agents now placed on this worker get their own socket (idempotent)."""
        for name in names:
            if name not in self.agents:
                self.agents.append(name)
            if self.shared is not None:
                self._serve(name)

    async def remove(self, names):
        for name in names:
            server = self.servers.pop(name, None)
            self.threads.pop(name, None)
            if name in self.agents:
                self.agents.remove(name)
            if server is not None:
                await asyncio.to_thread(server.shutdown)
                server.server_close()
                Path(server.server_address).unlink(missing_ok=True)

    def bind(self, name):
        if name not in self.servers:
            raise ValueError(f"local_repo has no socket for {name}")
        return {
            "env": {
                "LEGION_LOCAL_REPO_URL": URL,
                "LEGION_LOCAL_REPO_SOCKET": SOCKET_TARGET,
                "GIT_SSH_COMMAND": f"python3 {TRANSPORT_TARGET}",
                "GIT_SSH_VARIANT": "ssh",
                "LEGION_LOCAL_REPO_AGENT": name,
            },
            "mounts": [
                {"type": "bind", "source": str(self.servers[name].server_address),
                 "target": SOCKET_TARGET, "read_only": True},
                {"type": "bind", "source": str(TRANSPORT), "target": TRANSPORT_TARGET, "read_only": True},
            ],
            "metadata": {**self.metadata, "agent": name},
        }

    async def prepare_agent(self, trial):
        """Before the agent's first model call: make sure `git` exists, and check `python3` for the transport.
        It changes no Git configuration: the original task's VCS settings stay as they are."""
        agent, environment = trial.agent, trial.agent_environment
        await agent.ensure_system_dependencies(environment, ("git",))
        check = await environment.exec(command="command -v python3 >/dev/null 2>&1", user="root")
        if check.return_code != 0:
            raise RuntimeError("local_repo needs python3 in the task image for its Git transport")

    async def wait(self):
        while all(thread.is_alive() for thread in self.threads.values()):
            await asyncio.sleep(1)
        raise RuntimeError("local_repo server stopped")

    async def export(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if not (self.repository / "HEAD").is_file():
            write_json(directory / "repository.json", {**self.metadata, "started": False})
            return {"metadata": "repository.json"}

        def snapshot():
            lock = self.shared.push_lock if self.shared else threading.Lock()
            with lock:  # one consistent cut of refs, bundle and push log: no push in progress
                current = refs(self.repository)
                git(self.repository, "bundle", "create", str(directory / "repository.bundle"), "--all")
                pushes = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.is_file() else []
            return {**self.metadata, "refs": current, "main": current.get("refs/heads/main"),
                    "pushes": pushes}

        write_json(directory / "repository.json", await asyncio.to_thread(snapshot))
        return {"repository": "repository.bundle", "metadata": "repository.json"}

    async def stop(self):
        if self.shared is not None:
            with self.shared.state_lock:
                self.shared.stopping = True
                for process in self.shared.processes:
                    process.kill()
                for connection in self.shared.connections:
                    try:
                        connection.shutdown(2)
                    except OSError:
                        pass
        for server in list(self.servers.values()):
            await asyncio.to_thread(server.shutdown)
            server.server_close()
        for thread in self.threads.values():
            thread.join(timeout=5)
        self.servers, self.threads = {}, {}
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
        if self.lock is not None:
            self.lock.close()
            self.lock = None

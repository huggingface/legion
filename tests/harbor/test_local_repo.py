"""resources.local_repo against real Git over smart HTTP. The
gateway's /git route is stood in for by a small server that does what the gateway does with the
resource's `repository`, `hooks` and `git_env()`: token -> REMOTE_USER, then `git http-backend`."""

import asyncio
import http.server
import json
import os
import subprocess
import tarfile
import threading

import pytest

from legion.harbor.builtin.resources import local_repo

SEED_ENV = {"GIT_AUTHOR_NAME": "seed", "GIT_AUTHOR_EMAIL": "seed@x.invalid",
            "GIT_COMMITTER_NAME": "seed", "GIT_COMMITTER_EMAIL": "seed@x.invalid",
            "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00",
            "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
AGENTS = ["agent-001", "agent-002"]


def git_out(*args, env=None, check=True):
    proc = subprocess.run(["git", *args], env={**os.environ, **SEED_ENV, **(env or {})},
                          capture_output=True, text=True, check=False, timeout=30)
    if check:
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()
    return proc


def make_seed(path, files):
    path.mkdir(parents=True)
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git_out("-C", str(path), "init", "-q", "-b", "main")
    git_out("-C", str(path), "add", "-A")
    git_out("-C", str(path), "commit", "-q", "-m", "Task source")
    return git_out("-C", str(path), "rev-parse", "HEAD")


def serve(resource):
    """The gateway's /git/repo.git route, enough for tests: returns (url, {agent: token})."""
    tokens = {f"token-{name}": name for name in AGENTS}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def body(self):
            if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))
            data = b""
            while size := int(self.rfile.readline().split(b";")[0], 16):
                data += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
            return data

        def do_GET(self):
            self.git()

        def do_POST(self):
            self.git()

        def git(self):
            path, _, query = self.path.partition("?")
            agent = tokens.get(self.headers.get("X-World-Token"))
            if agent is None or not path.startswith("/git/repo.git/"):
                self.send_error(401 if agent is None else 404)
                return
            body = self.body() if self.command == "POST" else b""
            env = resource.git_env({
                "GIT_PROJECT_ROOT": str(resource.repository.parent), "GIT_HTTP_EXPORT_ALL": "1",
                "PATH_INFO": path.removeprefix("/git"), "QUERY_STRING": query,
                "REQUEST_METHOD": self.command, "REMOTE_USER": agent,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(len(body)),
                "HTTP_CONTENT_ENCODING": self.headers.get("Content-Encoding", "")})
            out = subprocess.run(["git", "-c", f"core.hooksPath={resource.hooks}", "http-backend"],
                                 input=body, env=env, capture_output=True, timeout=60).stdout
            head, _, content = out.partition(b"\r\n\r\n")
            headers = dict(line.split(": ", 1) for line in head.decode().split("\r\n") if line)
            self.send_response(int(headers.pop("Status", "200").split()[0]))
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/git/repo.git"
    return server, url, {name: token for token, name in tokens.items()}


@pytest.fixture
def team(tmp_path):
    """A started resource on a seed, its stand-in gateway, and a function giving an agent's
    plain-Git command (clone, push) with the agent's token header."""
    resources = []

    async def start(files, **options):
        seed_commit = make_seed(tmp_path / "seed", files)
        resource = local_repo.Resource(
            {"seed_repository": str(tmp_path / "seed"), "seed_commit": seed_commit,
             "workspace": "/app", **options}, state_dir=tmp_path / "state", agents=[], secrets=[])
        await resource.start()
        server, url, tokens = serve(resource)
        resources.append((resource, server))

        def as_agent(name, *args, check=True):
            header = f"http.extraHeader=X-World-Token: {tokens[name]}"
            return git_out("-c", header, *args, check=check)

        return resource, url, tokens, seed_commit, as_agent

    yield start
    for resource, server in resources:
        server.shutdown()
        asyncio.run(resource.stop())


async def test_program_tar_is_main_whatever_its_gitattributes(tmp_path, team):
    """The tree's .gitattributes cannot hide files from program.tar or rewrite them."""
    source = {".gitattributes": "src/** export-ignore\nversion.txt export-subst\n",
              "src/core.py": "x = 1\n", "version.txt": "$Format:%H$\n"}
    resource, _, _, _, _ = await team(source)
    await resource.export(tmp_path / "export")
    with tarfile.open(tmp_path / "export/program.tar") as program:
        tree = {m.name: program.extractfile(m).read().decode() for m in program.getmembers()
                if m.isfile()}
    assert tree == source


async def test_a_main_above_export_max_is_reported_not_archived(tmp_path, team):
    resource, _, _, seed_commit, _ = await team({"big.txt": "x" * 4096}, export_max=1024)
    files = await resource.export(tmp_path / "export")
    assert "program" not in files and not (tmp_path / "export/program.tar").exists()
    commit = json.loads((tmp_path / "export/commit.json").read_text())
    assert commit == {"commit": seed_commit, "branch": "main", "workspace": "/app",
                      "seed_commit": seed_commit, "tree_bytes": 4096, "export": "too_large",
                      "export_max": 1024}


async def test_the_quota_counts_history_and_many_small_blobs(tmp_path, team):
    """The quota bounds everything all branches reach, uncompressed: many small, highly
    compressible files are refused once their total passes it, also across pushes."""
    resource, url, _, _, as_agent = await team({"README": "seed\n"}, quota=400_000)
    assert git_out("-C", str(resource.repository), "config", "receive.maxInputSize") == str(
        100 << 20)
    clone = tmp_path / "clone"
    as_agent("agent-001", "clone", "-q", url, str(clone))

    def add_files(prefix, count=20):  # 8 KiB files, each different, compressing to almost nothing
        for i in range(count):
            (clone / f"{prefix}{i}.txt").write_text(f"{prefix}{i}\n" + "0" * 8192)
        git_out("-C", str(clone), "add", "-A")
        git_out("-C", str(clone), "commit", "-q", "-m", prefix)

    add_files("a")  # about 165 kB of 400 kB
    as_agent("agent-001", "-C", str(clone), "push", "-q", "origin", "HEAD:main")
    git_out("-C", str(clone), "rm", "-q", "a*.txt")  # gone from the tree, still in history
    add_files("b")
    add_files("c")
    refused = as_agent("agent-001", "-C", str(clone), "push", "origin", "HEAD:side", check=False)
    assert refused.returncode and "over its quota of 400000" in refused.stderr, refused.stderr
    assert "side" not in git_out("-C", str(resource.repository), "branch")
    metadata_dir = tmp_path / "export"
    await resource.export(metadata_dir)
    pushes = json.loads((metadata_dir / "repository.json").read_text())["pushes"]
    assert [p["accepted"] for p in pushes] == [True, False]
    git_out("-C", str(clone), "reset", "-q", "--hard", "HEAD~1")  # b alone fits: about 330 kB
    as_agent("agent-001", "-C", str(clone), "push", "-q", "origin", "HEAD:side")
    # Two pushes at once that each fit (about 50 kB) but not together: exactly one lands.
    base = git_out("-C", str(clone), "rev-parse", "HEAD")
    for branch in ("x", "y"):
        git_out("-C", str(clone), "checkout", "-q", "-b", branch, base)
        add_files(branch, count=6)
    racing = await asyncio.gather(*(asyncio.to_thread(
        as_agent, "agent-001", "-C", str(clone), "push", "origin", f"{b}:{b}", check=False)
        for b in ("x", "y")))
    assert sorted(r.returncode == 0 for r in racing) == [False, True]


async def test_an_old_host_git_is_refused(tmp_path, monkeypatch):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "git").write_text("#!/bin/sh\necho 'git version 2.39.0'\n")
    (fake / "git").chmod(0o755)
    resource = local_repo.Resource({"seed_repository": "/seed", "seed_commit": "a" * 40,
                                    "workspace": "/app"}, state_dir=tmp_path / "state",
                                   agents=[], secrets=[])
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    with pytest.raises(RuntimeError, match=r"needs host Git 2\.39\.1"):
        await resource.start()


async def test_options_and_reused_state_are_checked(tmp_path, team):
    options = {"seed_repository": "/seed", "seed_commit": "a" * 40, "workspace": "/app"}
    for bad in ({"workspace": "/app"}, {**options, "workspace": "app"},
                {**options, "seed_commit": "abc"}, {**options, "quota": 0}):
        with pytest.raises(ValueError):
            local_repo.Resource(bad, state_dir=tmp_path / "bad", agents=[], secrets=[])
    resource, _, _, seed_commit, _ = await team({"a.txt": "a\n"})
    other = tmp_path / "other"
    other_commit = make_seed(other, {"b.txt": "b\n"})
    for commit, state, error in ((seed_commit[::-1], tmp_path / "wrong", "not the prepared"),
                                 (other_commit, resource.state_dir, "not seed_commit")):
        again = local_repo.Resource({**options, "seed_repository": str(other),
                                     "seed_commit": commit}, state_dir=state, agents=[],
                                    secrets=[])
        if state == resource.state_dir:
            await resource.stop()  # the state's lock: one worker at a time
        with pytest.raises(ValueError, match=error):
            await again.start()
        await again.stop()

"""resources.local_repo and the local_workspace tools against real Git, through the real
gateway's /git route (smart HTTP, the token's agent as REMOTE_USER)."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from legion.harbor.builtin.resources import gateway, local_repo
from legion.harbor.instructions import build_agent_instructions
from legion.harbor.tools.bundle import build_tool_bundle

TOOLS_DIR = Path(local_repo.__file__).parents[1] / "tools"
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


@pytest.fixture
async def team(tmp_path):
    """A started resource on a seed behind a real gateway (its /git route), and an agent's
    plain Git (clone, push) with the agent's token header, in a thread: the gateway serves on
    the test's loop."""
    started = []

    async def start(files, *, checkpoint=None, **options):
        """files: the seed's; None starts main as the empty seed."""
        if files is not None:
            options.update(seed_repository=str(tmp_path / "seed"),
                           seed_commit=make_seed(tmp_path / "seed", files))
        resource = local_repo.Resource({"workspace": "/app", **options},
                                       state_dir=tmp_path / "state", agents=[], secrets=[])
        resource.checkpoint_store = checkpoint
        await resource.start()
        seed_commit = resource.seed_commit
        gw = gateway.Resource({"port": 0}, state_dir=tmp_path / "gateway", agents=[], secrets=[])
        gw.git = resource
        started.append((resource, gw))
        await gw.start()
        tokens = {name: gw.bind(name)["env"]["LEGION_LOCAL_REPO_TOKEN"] for name in AGENTS}

        async def as_agent(name, *args, check=True):
            header = f"http.extraHeader=X-World-Token: {tokens[name]}"
            return await asyncio.to_thread(git_out, "-c", header, *args, check=check)

        return resource, f"{gw.url}/git/repo.git", tokens, seed_commit, as_agent

    yield start
    for resource, gw in started:
        await gw.stop()
        await resource.stop()


def portable_tools(tmp_path):
    bundle = build_tool_bundle(TOOLS_DIR, ["local_workspace.*"], tmp_path / "tools.tar.gz")
    assert bundle.manifest["requires"] == ["gateway", "local_repo"]
    portable = tmp_path / "portable"
    with tarfile.open(bundle.archive) as archive:
        archive.extractall(portable, filter="data")
    return portable


def old_git(tmp_path):
    """A PATH directory whose git ignores GIT_CONFIG_COUNT/KEY_<n>/VALUE_<n>, as Git before
    2.31 does (Ubuntu 20.04 ships 2.25, Debian 11 2.30.2)."""
    folder = tmp_path / "old-git"
    folder.mkdir(exist_ok=True)
    git = shutil.which("git")
    (folder / "git").write_text(f'#!/bin/sh\nunset GIT_CONFIG_COUNT\nexec {git} "$@"\n')
    (folder / "git").chmod(0o755)
    return folder


def agent_env(tmp_path, portable, resource, url, tokens, name, files):
    """An agent's own task folder ("/app") holding `files`, and the env its tools run with."""
    folder = tmp_path / name / "app"
    folder.mkdir(parents=True)
    for file, text in files.items():
        (folder / file).write_text(text)
    env = {"PATH": f"{old_git(tmp_path)}:{os.environ['PATH']}",  # the token must not need 2.31
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
           **resource.bind(name)["env"], "LEGION_LOCAL_REPO_WORKSPACE": str(folder),
           "LEGION_LOCAL_REPO_GIT_DIR": str(tmp_path / name / "team-git"),
           "LEGION_LOCAL_REPO_URL": url, "LEGION_LOCAL_REPO_TOKEN": tokens[name],
           "LEGION_TOOLS_MANIFEST": str(portable / "manifest.json")}
    return env, folder


async def workspace_tool(bundle, env, name, ok=True, **args):
    proc = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-S", str(bundle / "bin/legion-tool"),
                         "local_workspace." + name, "--json", json.dumps(args)],
        env=env, capture_output=True, text=True, timeout=60, check=False)
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return json.loads(proc.stdout) if ok else proc.stdout + proc.stderr


async def test_two_agents_share_one_workspace_and_export_one_program(tmp_path, team):
    source = {"app.py": "def run(): return 0\n", "data.txt": "a\n"}
    resource, url, tokens, seed_commit, as_agent = await team(source, quota=100_000)
    for name in AGENTS:
        binding = resource.bind(name)["env"]
        assert binding["LEGION_LOCAL_REPO_GIT_DIR"] == local_repo.GIT_DIR_TARGET
        assert not {"GIT_DIR", "GIT_WORK_TREE"} & binding.keys()  # plain git stays normal
    portable, envs, folders = portable_tools(tmp_path), {}, {}
    for name in AGENTS:  # each agent's own untouched task folder
        envs[name], folders[name] = agent_env(tmp_path, portable, resource, url, tokens, name,
                                              source)
    path = envs["agent-001"]["PATH"]
    a, b = folders["agent-001"], folders["agent-002"]
    ea, eb = envs["agent-001"], envs["agent-002"]
    git_out("-C", str(a), "init", "-q", "-b", "task")  # a task-owned .git the verifier may use
    git_out("-C", str(a), "commit", "-q", "--allow-empty", "-m", "task-owned")
    task_head = git_out("-C", str(a), "rev-parse", "HEAD")

    unauthorized = {**eb, "LEGION_LOCAL_REPO_TOKEN": "wrong"}
    assert "Git failed" in await workspace_tool(portable, unauthorized, "status", ok=False)
    assert "##" in (await workspace_tool(portable, ea, "status"))["status"]  # attaches lazily
    attached = await workspace_tool(portable, ea, "attach")
    assert attached["kept"] and attached["head"] == seed_commit
    config = Path(ea["LEGION_LOCAL_REPO_GIT_DIR"]) / "config"
    assert config.stat().st_mode & 0o777 == 0o600 and tokens["agent-001"] in config.read_text()
    (a / "app.py").write_text("def run(): return 1\n")  # edited in place, in the task folder
    await workspace_tool(portable, ea, "commit", files=["app.py"], message="Fix run")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]

    # A stale publisher: B's push from the seed is refused and leaves B's work as it was,
    # then publish merges A's work first.
    (b / "data.txt").write_text("b\n")
    stale = await workspace_tool(portable, eb, "commit", files=["data.txt"], message="Data")
    shell = ["--git-dir=" + eb["LEGION_LOCAL_REPO_GIT_DIR"], "--work-tree=" + str(b)]
    refused = await asyncio.to_thread(  # the shell_git form: its config sends B's token
        git_out, *shell, "push", "--force", "team", "HEAD:refs/heads/main", env={"PATH": path},
        check=False)  # forced: the server decides
    assert refused.returncode and "only fast-forward updates" in refused.stderr
    assert git_out(*shell, "rev-parse", "HEAD") == stale["commit"]
    assert (b / "data.txt").read_text() == "b\n"
    published = await workspace_tool(portable, eb, "publish")
    assert published["ok"] and (b / "app.py").read_text() == "def run(): return 1\n"
    assert (await workspace_tool(portable, ea, "sync"))["ok"]
    assert (a / "data.txt").read_text() == "b\n"
    assert git_out("-C", str(a), "rev-parse", "HEAD") == task_head  # task-owned .git untouched

    (a / "data.txt").write_text("from a\n")  # both edit the same line: a real conflict
    await workspace_tool(portable, ea, "commit", files=["data.txt"], message="A data")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]
    (b / "data.txt").write_text("from b\n")
    await workspace_tool(portable, eb, "commit", files=["data.txt"], message="B data")
    conflict = await workspace_tool(portable, eb, "publish")
    assert not conflict["ok"] and conflict["stage"] == "merge"
    assert "<<<<<<<" in (b / "data.txt").read_text()

    # A shell_git merge can also be unresolved while HEAD already equals team/main.
    # Publish must retain conflict recovery instead of reporting nothing_to_publish.
    git_out(*shell, "merge", "--abort")
    git_out(*shell, "branch", "pending", "HEAD")
    git_out(*shell, "reset", "-q", "--hard", "refs/remotes/team/main")
    conflicted = git_out(*shell, "-c", "core.editor=true", "merge", "--no-edit", "pending",
                         check=False)
    assert conflicted.returncode != 0
    unresolved = await workspace_tool(portable, eb, "publish")
    assert unresolved["stage"] == "conflict" and unresolved["commits_pushed"] == 0
    assert unresolved["files"] == ["data.txt"]
    (b / "data.txt").write_text("from a and b\n")
    await workspace_tool(portable, eb, "commit", files=["data.txt"], message="Merge both")
    final = await workspace_tool(portable, eb, "publish")
    assert final["ok"]

    # Over the quota: publishing again cannot help, and the hint's undo keeps the files.
    (a / "big.bin").write_text("x" * 150_000)
    await workspace_tool(portable, ea, "commit", files=["big.bin"], message="Big")
    over = await workspace_tool(portable, ea, "publish")
    assert not over["ok"] and "over its quota" in over["detail"]
    undo = over["next"].split(": ", 1)[1].split(". Then", 1)[0]
    assert undo.endswith("reset refs/remotes/team/main")
    await asyncio.to_thread(subprocess.run, undo, shell=True, cwd=a, env=ea, check=True)
    after_undo = await workspace_tool(portable, ea, "publish")
    assert (a / "big.bin").is_file()
    assert not after_undo["ok"] and after_undo["stage"] == "nothing_to_publish"
    assert after_undo["commits_pushed"] == 0

    # Shell Git with a valid token still meets the server's policy: no rewrite, tag or delete.
    clone = tmp_path / "clone"
    await as_agent("agent-001", "clone", "-q", url, str(clone))
    for refspec in (seed_commit + ":refs/heads/main", "HEAD:refs/tags/forbidden",
                    ":refs/heads/main"):
        refused = await as_agent("agent-001", "-C", str(clone), "push", "--force", "origin",
                                 refspec, check=False)
        assert refused.returncode and "remote rejected" in refused.stderr, refused.stderr

    (a / "app.py").write_text("broken = True\n")  # an individual workspace that differs from main
    files = await resource.export(tmp_path / "export")
    assert set(files) == {"repository", "metadata", "submission", "program"}
    commit = json.loads((tmp_path / "export/commit.json").read_text())
    assert commit["commit"] == final["head"] and commit["export"] == "ok"
    assert commit["seed_commit"] == seed_commit
    with tarfile.open(tmp_path / "export/program.tar") as program:
        tree = {m.name: program.extractfile(m).read().decode() for m in program.getmembers()
                if m.isfile()}
    assert tree == {"app.py": "def run(): return 1\n", "data.txt": "from a and b\n"}
    metadata = json.loads((tmp_path / "export/repository.json").read_text())
    assert metadata["main"] == final["head"]
    pushes = [(p["agent"], p["accepted"]) for p in metadata["pushes"]]
    assert pushes == [("agent-001", True), ("agent-002", False), ("agent-002", True),
                      ("agent-001", True), ("agent-002", True), ("agent-001", False),
                      ("agent-001", False), ("agent-001", False), ("agent-001", False)]
    assert metadata["pushes"][0]["changed"]["refs/heads/main"][0] == seed_commit


async def test_publish_requires_team_commits(tmp_path, team):
    source = {"app.py": "original\n", "staged.py": "original\n"}
    resource, url, tokens, seed, _ = await team(source)
    portable = portable_tools(tmp_path)
    env, folder = agent_env(tmp_path, portable, resource, url, tokens, "agent-001", source)
    await workspace_tool(portable, env, "attach")
    (folder / "app.py").write_text("changed\n")
    (folder / "staged.py").write_text("staged\n")
    git_out("--git-dir=" + env["LEGION_LOCAL_REPO_GIT_DIR"],
            "--work-tree=" + str(folder), "add", "staged.py")
    for i in range(25):
        (folder / f"z{i:02}.txt").write_text("new\n")
    result = await workspace_tool(portable, env, "publish")
    assert result["ok"] is False and result["stage"] == "nothing_to_publish"
    assert result["head"] == seed and result["commits_pushed"] == 0
    assert " M app.py" in result["files"] and "M  staged.py" in result["files"]
    assert "?? z00.txt" in result["files"]
    assert result["stray_git"] is False
    assert "local_workspace.commit" in result["next"] and "your own checked" in result["next"]
    assert result["synced"] is False and "prevented sync" in result["detail"]
    assert result["truncated"] and len(result["files"]) == 20
    assert local_repo.refs(resource.repository)["refs/heads/main"] == seed
    assert (folder / "app.py").read_text() == "changed\n"
    assert (folder / "staged.py").read_text() == "staged\n"
    assert (folder / "z00.txt").read_text() == "new\n"


async def test_publish_warns_about_task_git_commits(tmp_path, team):
    source = {"app.py": "original\n"}
    resource, url, tokens, seed, _ = await team(source)
    portable = portable_tools(tmp_path)
    env, folder = agent_env(tmp_path, portable, resource, url, tokens, "agent-001", source)
    # A task-provided repo exists before the first tool attaches the team checkout.
    git_out("-C", str(folder), "init", "-q", "-b", "master")
    (folder / "app.py").write_text("changed\n")
    (folder / "new.txt").write_text("new\n")
    git_out("-C", str(folder), "add", "-A")
    git_out("-C", str(folder), "commit", "-q", "-m", "Task-local changes")
    task_head = git_out("-C", str(folder), "rev-parse", "HEAD")
    assert git_out("-C", str(folder), "status", "--porcelain") == ""
    result = await workspace_tool(portable, env, "publish")
    assert result["ok"] is False and result["stage"] == "nothing_to_publish"
    assert result["head"] == seed and result["commits_pushed"] == 0
    assert result["stray_git"] is True and str(folder / ".git") in result["detail"]
    assert any("app.py" in file for file in result["files"])
    assert any("new.txt" in file for file in result["files"])
    assert "local_workspace.commit" in result["next"] and "your own checked" in result["next"]
    assert local_repo.refs(resource.repository)["refs/heads/main"] == seed
    assert git_out("-C", str(folder), "rev-parse", "HEAD") == task_head

    # The supported commit/publish workflow still works with the task's .git present.
    committed = await workspace_tool(portable, env, "commit", files=["app.py", "new.txt"],
                                     message="Share task changes")
    published = await workspace_tool(portable, env, "publish")
    assert published == {"ok": True, "head": committed["commit"], "commits_pushed": 1}
    assert local_repo.refs(resource.repository)["refs/heads/main"] == committed["commit"]
    assert git_out("-C", str(folder), "rev-parse", "HEAD") == task_head
    clean = await workspace_tool(portable, env, "publish")
    assert clean["stage"] == "nothing_to_publish" and clean["commits_pushed"] == 0
    assert clean["files"] == [] and clean["stray_git"] is True


async def test_publish_counts_commits_and_reports_clean_noops(tmp_path, team):
    source = {"app.py": "original\n"}
    resource, url, tokens, seed, _ = await team(source)
    portable = portable_tools(tmp_path)
    env, folder = agent_env(tmp_path, portable, resource, url, tokens, "agent-001", source)
    clean = await workspace_tool(portable, env, "publish")
    assert clean["ok"] is False and clean["stage"] == "nothing_to_publish"
    assert clean["head"] == seed and clean["commits_pushed"] == 0
    assert clean["files"] == [] and not clean["stray_git"] and not clean["truncated"]
    assert clean["synced"] is True and "no further action" in clean["next"]
    for text in ("first\n", "second\n"):
        (folder / "app.py").write_text(text)
        committed = await workspace_tool(portable, env, "commit", files=["app.py"], message=text)
    result = await workspace_tool(portable, env, "publish")
    assert result == {"ok": True, "head": committed["commit"], "commits_pushed": 2}
    assert local_repo.refs(resource.repository)["refs/heads/main"] == committed["commit"]
    again = await workspace_tool(portable, env, "publish")
    assert again["ok"] is False and again["commits_pushed"] == 0 and again["files"] == []

    # A clean agent behind main fetches/merges before reporting no local commits to publish.
    other, other_folder = agent_env(tmp_path, portable, resource, url, tokens, "agent-002", source)
    caught_up = await workspace_tool(portable, other, "publish")
    assert caught_up["stage"] == "nothing_to_publish" and caught_up["commits_pushed"] == 0
    assert caught_up["head"] == committed["commit"] and caught_up["files"] == []
    assert (other_folder / "app.py").read_text() == "second\n"

    # Recount after fetch: a stale tracking ref can say HEAD is ahead even though main
    # already has the commits. This does not exercise a race during push itself.
    git_out("--git-dir=" + other["LEGION_LOCAL_REPO_GIT_DIR"], "update-ref",
            "refs/remotes/team/main", seed)
    refreshed = await workspace_tool(portable, other, "publish")
    assert refreshed["stage"] == "nothing_to_publish" and refreshed["commits_pushed"] == 0
    assert refreshed["head"] == committed["commit"]
    assert "already on the team's main" in refreshed["detail"]
    assert "do not redo" in refreshed["detail"] and "no further action" in refreshed["next"]

    git_out("--git-dir=" + other["LEGION_LOCAL_REPO_GIT_DIR"], "update-ref", "-d",
            "refs/remotes/team/main")
    restored = await workspace_tool(portable, other, "publish")
    assert restored["stage"] == "nothing_to_publish" and restored["synced"] is True
    assert restored["head"] == committed["commit"]


async def test_workspace_instruction_examples_run_as_written(tmp_path, team):
    source = {"app.py": "original\n"}
    resource, url, tokens, _, _ = await team(source)
    portable = portable_tools(tmp_path)
    env, folder = agent_env(tmp_path, portable, resource, url, tokens, "agent-001", source)
    manifest = json.loads((portable / "manifest.json").read_text())
    text = build_agent_instructions("agent-001", {"agent-001": None}, manifest)
    assert "bash commands" in text and "not native tool calls" in text
    assert text.count("Do not run `git init` or plain `git commit` in the task folder") == 1
    assert text.count("not native tool calls") == 1 and "/workspace" not in text
    assert "NOT the shared team repository" in text
    assert "nothing_to_publish" in text and "needs no action" in text
    assert "leave unchanged starter" in text
    script = text.split("```sh\n", 1)[1].split("\n```", 1)[0]
    command = f"{shlex.quote(sys.executable)} -S {shlex.quote(str(portable / 'bin/legion-tool'))}"
    result = await asyncio.to_thread(
        subprocess.run, ["bash", "-ec", script.replace("legion-tool", command)],
        cwd=folder, env={**env, "TMPDIR": str(tmp_path)}, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    synced, committed, published = map(json.loads, result.stdout.splitlines())
    assert synced["ok"] is True
    assert published == {"ok": True, "head": committed["commit"], "commits_pushed": 1}
    assert (folder / "src/main.py").read_text() == 'print("Hello, world!")\n'


async def test_program_tar_is_main_whatever_its_gitattributes(tmp_path, team):
    """The tree's .gitattributes cannot hide files from program.tar or rewrite them."""
    source = {".gitattributes": "src/** export-ignore\nversion.txt export-subst\n"
                                "run.sh text eol=crlf\nid.txt ident\n",
              "src/core.py": "x = 1\n", "version.txt": "$Format:%H$\n",
              "run.sh": "#!/bin/sh\necho ok\n", "id.txt": "$Id$\n"}
    resource, _, _, _, _ = await team(source)
    await resource.export(tmp_path / "export")
    with tarfile.open(tmp_path / "export/program.tar") as program:
        tree = {m.name: program.extractfile(m).read().decode() for m in program.getmembers()
                if m.isfile()}
    assert tree == source
    written = json.loads((tmp_path / "export/commit.json").read_text())["program_bytes"]
    assert local_repo.tar_bound(resource.repository, "main") == written  # what pre-receive uses


async def test_main_stays_under_export_max_and_branches_under_the_cap(tmp_path, team):
    """The limit is on the tar itself: empty files hold no content but 512 bytes of header
    each. A push cannot take main over it, and pushes cannot pass the branch cap, even at once."""
    resource, url, _, seed_commit, as_agent = await team(
        {f"empty-{i}.txt": "" for i in range(100)}, export_max=61_440)  # the seed's tar: 61440
    clone = tmp_path / "clone"
    await as_agent("agent-001", "clone", "-q", url, str(clone))
    for i in range(20):
        (clone / f"more-{i}.txt").write_text("")
    git_out("-C", str(clone), "add", "-A")
    git_out("-C", str(clone), "commit", "-q", "-m", "more")
    refused = await as_agent("agent-001", "-C", str(clone), "push", "origin", "HEAD:main",
                             check=False)
    assert refused.returncode and "over the export limit of 61440" in refused.stderr
    await as_agent("agent-001", "-C", str(clone), "push", "-q", "origin", "HEAD:side")
    count = local_repo.BRANCHES * 3 // 5  # two of these pass the cap together, not alone
    racing = await asyncio.gather(*(
        as_agent("agent-001", "-C", str(clone), "push", "origin",
                 *(f"HEAD:refs/heads/{p}{i}" for i in range(count)), check=False)
        for p in "xy"))
    assert sorted(r.returncode == 0 for r in racing) == [False, True]
    assert any("more than 1000 branches" in r.stderr for r in racing)
    assert len(local_repo.refs(resource.repository)) == 2 + count
    resource.options.export_max = 1024  # the export's own cap, behind start and pre-receive
    files = await resource.export(tmp_path / "export")
    assert "program" not in files and not (tmp_path / "export/program.tar").exists()
    commit = json.loads((tmp_path / "export/commit.json").read_text())
    assert commit == {"commit": seed_commit, "branch": "main", "workspace": "/app",
                      "seed_commit": seed_commit, "export": "too_large", "export_max": 1024}


async def test_the_quota_holds_when_a_post_receive_fails(tmp_path, team):
    """A push whose post-receive fails after Git updated the refs still counts."""
    resource, url, _, _, as_agent = await team({"seed.txt": "seed\n"}, quota=100_000)
    clone = tmp_path / "clone"
    await as_agent("agent-001", "clone", "-q", url, str(clone))
    hook = Path(resource.hooks) / "post-receive"
    original = hook.read_text()
    hook.write_text("#!/bin/sh\nexit 1\n")
    for name in ("a.txt", "b.txt"):
        (clone / name).write_text(name[0] * 60_000)  # 60 kB, compressing to almost nothing
        git_out("-C", str(clone), "add", name)
        git_out("-C", str(clone), "commit", "-q", "-m", name)
        pushed = await as_agent("agent-001", "-C", str(clone), "push", "origin", "HEAD:main",
                          check=False)
        hook.write_text(original)
    assert "over its quota of 100000" in pushed.stderr and pushed.returncode
    assert local_repo.size(resource.repository, "--all") < 100_000


async def test_a_push_removes_what_killed_pushes_left(tmp_path, team):
    """A push the gateway killed can leave its quarantine and a branch's ref lock behind: the
    next push removes those older than 3 minutes, never a fresh one (a push in progress)."""
    resource, url, _, _, as_agent = await team({"seed.txt": "seed\n"})
    objects, heads = resource.repository / "objects", resource.repository / "refs" / "heads"
    old = [objects / "tmp_objdir-incoming-old", heads / "main.lock", heads / "team" / "x.lock"]
    fresh = objects / "tmp_objdir-incoming-fresh"
    (old[0] / "pack").mkdir(parents=True)
    fresh.mkdir()
    old[2].parent.mkdir()
    for lock in old[1:]:
        lock.write_text("0" * 40 + "\n")
    hour_ago = time.time() - 3600
    for path in old:
        os.utime(path, (hour_ago, hour_ago))
    clone = tmp_path / "clone"
    await as_agent("agent-001", "clone", "-q", url, str(clone))
    git_out("-C", str(clone), "commit", "-q", "--allow-empty", "-m", "after a killed push")
    await as_agent("agent-001", "-C", str(clone), "push", "-q", "origin", "HEAD:main")  # no lock
    assert not any(path.exists() for path in old) and fresh.is_dir()


async def test_the_quota_counts_history_and_many_small_blobs(tmp_path, team):
    """The quota bounds everything all branches reach, uncompressed: many small, highly
    compressible files are refused once their total passes it, also across pushes."""
    resource, url, _, _, as_agent = await team({"README": "seed\n"}, quota=400_000)
    assert git_out("-C", str(resource.repository), "config", "receive.maxInputSize") == str(
        20 << 20)
    clone = tmp_path / "clone"
    await as_agent("agent-001", "clone", "-q", url, str(clone))

    def add_files(prefix, count=20):  # 8 KiB files, each different, compressing to almost nothing
        for i in range(count):
            (clone / f"{prefix}{i}.txt").write_text(f"{prefix}{i}\n" + "0" * 8192)
        git_out("-C", str(clone), "add", "-A")
        git_out("-C", str(clone), "commit", "-q", "-m", prefix)

    add_files("a")  # about 165 kB of 400 kB
    await as_agent("agent-001", "-C", str(clone), "push", "-q", "origin", "HEAD:main")
    git_out("-C", str(clone), "rm", "-q", "a*.txt")  # gone from the tree, still in history
    add_files("b")
    add_files("c")
    refused = await as_agent("agent-001", "-C", str(clone), "push", "origin", "HEAD:side",
                             check=False)
    assert refused.returncode and "over its quota of 400000" in refused.stderr, refused.stderr
    assert "side" not in git_out("-C", str(resource.repository), "branch")
    metadata_dir = tmp_path / "export"
    await resource.export(metadata_dir)
    pushes = json.loads((metadata_dir / "repository.json").read_text())["pushes"]
    assert [p["accepted"] for p in pushes] == [True, False]
    git_out("-C", str(clone), "reset", "-q", "--hard", "HEAD~1")  # b alone fits: about 330 kB
    await as_agent("agent-001", "-C", str(clone), "push", "-q", "origin", "HEAD:side")
    # Two pushes at once that each fit (about 50 kB) but not together: exactly one lands.
    base = git_out("-C", str(clone), "rev-parse", "HEAD")
    for branch in ("x", "y"):
        git_out("-C", str(clone), "checkout", "-q", "-b", branch, base)
        add_files(branch, count=6)
    racing = await asyncio.gather(*(
        as_agent("agent-001", "-C", str(clone), "push", "origin", f"{b}:{b}", check=False)
        for b in ("x", "y")))
    assert sorted(r.returncode == 0 for r in racing) == [False, True]


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_an_unreaped_push_holds_no_reservation():
    """A receive-pack killed under a worker that reaps nothing (PID 1) stays a zombie."""
    child = subprocess.Popen(["true"])
    while Path(f"/proc/{child.pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z":
        time.sleep(0.01)
    assert not local_repo._alive(child.pid) and local_repo._alive(os.getpid())
    child.wait()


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
    for bad in ({}, {**options, "workspace": "app"}, {**options, "seed_commit": "abc"},
                {**options, "quota": 0}):
        with pytest.raises(ValueError):
            local_repo.Resource(bad, state_dir=tmp_path / "bad", agents=[], secrets=[])
    for half in ({"seed_repository": "/seed"}, {"seed_commit": "a" * 40},
                 {"seed_repository": "/seed", "seed_commit": None}):
        with pytest.raises(ValueError, match="seed_repository and seed_commit together"):
            local_repo.Resource({"workspace": "/app", **half}, state_dir=tmp_path / "bad",
                                agents=[], secrets=[])
    resource, _, _, seed_commit, _ = await team({"a.txt": "a\n"})
    other = tmp_path / "other"
    other_commit = make_seed(other, {"b.txt": "b\n"})
    for seed, state, error in (
            ({"seed_repository": str(other), "seed_commit": seed_commit[::-1]},
             tmp_path / "wrong", "not the prepared"),
            ({"seed_repository": str(other), "seed_commit": other_commit},
             resource.state_dir, "not seed_commit"),
            ({}, resource.state_dir, "not seed_commit")):  # an empty seed on a prepared one's
        again = local_repo.Resource({"workspace": "/app", **seed}, state_dir=state, agents=[],
                                    secrets=[])
        if state == resource.state_dir:
            await resource.stop()  # the state's lock: one worker at a time
        with pytest.raises(ValueError, match=error):
            await again.start()
        await again.stop()
    small = local_repo.Resource({**options, "seed_repository": str(other), "export_max": 1024,
                                 "seed_commit": other_commit}, state_dir=tmp_path / "small",
                                agents=[], secrets=[])
    with pytest.raises(ValueError, match="10240 bytes, over local_repo.export_max 1024"):
        await small.start()  # every publish would be refused
    await small.stop()


async def test_untracked_additions_block_sync_and_publish_until_committed(tmp_path, team):
    resource, url, tokens, seed, _ = await team(None)
    portable = portable_tools(tmp_path)
    (ea, a), (eb, b) = (agent_env(tmp_path, portable, resource, url, tokens, name,
                                  {"executable": "reference\n"}) for name in AGENTS)
    for env, folder, command in ((ea, a, "cargo build"), (eb, b, "cargo test")):
        assert (await workspace_tool(portable, env, "sync"))["head"] == seed
        (folder / "compile.sh").write_text(command + "\n")
        (folder / "Cargo.toml").write_text('[package]\nname = "app"\n')
    files = ["Cargo.toml", "compile.sh"]
    await workspace_tool(portable, ea, "commit", files=files, message="Build the app")
    first = await workspace_tool(portable, ea, "publish")
    assert first["ok"]

    for tool in ("sync", "publish"):
        blocked = await workspace_tool(portable, eb, tool)
        assert not blocked["ok"] and blocked["stage"] == "untracked"
        assert blocked["files"] == files and not blocked["truncated"]
        assert "local_workspace.commit" in blocked["next"]
        assert "local_workspace.sync" in blocked["next"]
        if tool == "publish":
            assert blocked["commits_pushed"] == 0
        assert (await workspace_tool(portable, eb, "attach"))["head"] == seed
        assert (await workspace_tool(portable, eb, "diff"))["untracked"] == [*files, "executable"]
        assert (b / "compile.sh").read_text() == "cargo test\n"
        assert (b / "Cargo.toml").read_text() == (a / "Cargo.toml").read_text()
        assert local_repo.refs(resource.repository)["refs/heads/main"] == first["head"]

    # Explicit commit turns the differing addition into a normal add/add conflict.
    await workspace_tool(portable, eb, "commit", files=files, message="Test the app")
    conflict = await workspace_tool(portable, eb, "sync")
    assert not conflict["ok"] and conflict["stage"] == "merge"
    marked = (b / "compile.sh").read_text()
    assert "<<<<<<<" in marked and "cargo build" in marked and "cargo test" in marked
    assert (b / "Cargo.toml").read_text() == (a / "Cargo.toml").read_text()
    (b / "compile.sh").write_text("cargo build && cargo test\n")
    await workspace_tool(portable, eb, "commit", files=["compile.sh"], message="Build and test")
    final = await workspace_tool(portable, eb, "publish")
    assert final["ok"] and (await workspace_tool(portable, ea, "sync"))["head"] == final["head"]
    assert (a / "compile.sh").read_text() == "cargo build && cargo test\n"
    assert (b / "executable").read_text() == "reference\n"
    tree = git_out("-C", str(resource.repository), "ls-tree", "--name-only", "main")
    assert tree.splitlines() == files


async def test_publish_protects_ignored_files_on_diverged_branches(tmp_path, team):
    resource, url, tokens, _, _ = await team(None)
    portable = portable_tools(tmp_path)
    (ea, a), (eb, b) = (agent_env(tmp_path, portable, resource, url, tokens, name, {})
                        for name in AGENTS)
    (a / "src").mkdir()
    files = ["config file", "src/main.rs", "data"]
    for path in files:
        (a / path).write_text("team\n")
    await workspace_tool(portable, ea, "commit", files=files, message="Config")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]
    (b / ".gitignore").write_text("config file\nsrc\ndata/\n")
    (b / "data").mkdir()
    local = ["config file", "data/input", "src"]
    for path in local:
        (b / path).write_text("private\n")
    await workspace_tool(portable, eb, "commit", files=[".gitignore"], message="Ignore config")
    blocked = await workspace_tool(portable, eb, "publish")
    assert not blocked["ok"] and blocked["stage"] == "untracked"
    assert blocked["files"] == local and blocked["commits_pushed"] == 0
    backup = tmp_path / "saved"
    backup.mkdir()
    for path in ("config file", "data", "src"):
        (b / path).rename(backup / path)
    assert (await workspace_tool(portable, eb, "publish"))["ok"]
    assert all((backup / path).read_text() == "private\n" for path in local)
    assert all((b / path).read_text() == "team\n" for path in files)


async def test_sync_protects_ignored_nested_repo_on_diverged_branches(tmp_path, team):
    resource, url, tokens, _, _ = await team(None)
    portable = portable_tools(tmp_path)
    (ea, a), (eb, b) = (agent_env(tmp_path, portable, resource, url, tokens, name, {})
                        for name in AGENTS)
    (a / "vendor").mkdir()
    (a / "vendor/lib.rs").write_text("team")
    await workspace_tool(portable, ea, "commit", files=["vendor/lib.rs"], message="Add library")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]

    git_out("init", "-q", str(b))  # the task's own .git must not block all incoming paths
    git_out("init", "-q", str(b / "vendor"))
    (b / "vendor/lib.rs").write_text("private")
    (b / "unrelated").write_text("local")
    (b / ".gitignore").write_text("vendor/\n")
    await workspace_tool(portable, eb, "commit", files=[".gitignore"], message="Ignore vendor")
    blocked = await workspace_tool(portable, eb, "sync")
    assert (b / "vendor/lib.rs").read_text() == "private"
    assert blocked["stage"] == "untracked" and blocked["files"] == ["vendor/"]


async def test_untracked_paths_preserve_cr_escape_invalid_utf8_and_limit_output(tmp_path, team):
    resource, url, tokens, _, _ = await team(None)
    portable = portable_tools(tmp_path)
    (ea, a), (eb, b) = (agent_env(tmp_path, portable, resource, url, tokens, name, {})
                        for name in AGENTS)
    await workspace_tool(portable, ea, "attach")
    shell = ["--git-dir=" + ea["LEGION_LOCAL_REPO_GIT_DIR"], "--work-tree=" + str(a)]
    # Use shell_git for names the JSON commit tool cannot accept.
    for name in ("x\ry", os.fsdecode(b"caf\xe9")):
        (a / name).write_text("team")
        (b / name).write_text("mine")
    git_out(*shell, "add", "-A")
    git_out(*shell, "commit", "-qm", "Unusual names")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]
    blocked = await workspace_tool(portable, eb, "sync")
    assert blocked["files"] == [r"caf\xe9", "x\ry"] and not blocked["truncated"]

    more = [f"file{i:02}" for i in range(20)]
    for name in more:
        (a / name).write_text("team")
        (b / name).write_text("mine")
    await workspace_tool(portable, ea, "commit", files=more, message="More additions")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]
    blocked = await workspace_tool(portable, eb, "publish")
    assert blocked["stage"] == "untracked" and blocked["truncated"]
    assert blocked["files"] == [r"caf\xe9", *more[:19]]


async def test_sync_protects_local_copy_after_deletion(tmp_path, team):
    source = {"config": "original"}
    resource, url, tokens, _, _ = await team(source)
    portable = portable_tools(tmp_path)
    (ea, a), (eb, b) = (agent_env(tmp_path, portable, resource, url, tokens, name, source)
                        for name in AGENTS)
    (b / "config").unlink()
    (b / ".gitignore").write_text("config\n")
    await workspace_tool(portable, eb, "commit", files=["config", ".gitignore"], message="Untrack")
    (b / "config").write_text("private")
    (a / "config").write_text("team")
    await workspace_tool(portable, ea, "commit", files=["config"], message="Update")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]
    blocked = await workspace_tool(portable, eb, "sync")
    assert blocked["stage"] == "untracked" and blocked["files"] == ["config"]
    assert (b / "config").read_text() == "private"


async def test_sync_without_merge_base_reports_git_error(tmp_path, team):
    resource, url, tokens, _, _ = await team(None)
    portable = portable_tools(tmp_path)
    env, folder = agent_env(tmp_path, portable, resource, url, tokens, AGENTS[0], {})
    await workspace_tool(portable, env, "attach")
    shell = ["--git-dir=" + env["LEGION_LOCAL_REPO_GIT_DIR"], "--work-tree=" + str(folder)]
    git_out(*shell, "checkout", "--orphan", "unrelated")
    git_out(*shell, "commit", "--allow-empty", "-qm", "Unrelated")
    result = await workspace_tool(portable, env, "sync")
    assert result["stage"] == "merge" and "unrelated histories" in result["detail"]


async def test_an_empty_seed_leaves_the_starter_files_untracked(tmp_path, team):
    """Without a prepared seed, main starts as one empty-tree commit: a task folder that holds
    starter files syncs teammates' work without publishing its starter/reference files."""
    resource, url, tokens, seed_commit, _ = await team(None)
    assert git_out("-C", str(resource.repository), "ls-tree", "-r", seed_commit) == ""
    assert git_out("-C", str(resource.repository), "rev-list", "--count", "main") == "1"
    git_out("init", "-q", "--bare", str(tmp_path / "x.git"))
    assert local_repo.empty_seed(tmp_path / "x.git") == seed_commit  # the same on every run
    assert resource.metadata["seed_commit"] == resource.metadata["initial_commit"] == seed_commit
    assert resource.bind("agent-001")["env"]["LEGION_LOCAL_REPO_SEED"] == seed_commit
    starter = {"main.py": "print('hi')\n", ".gitignore": "build/\n", "notes.txt": "todo\n",
               "README.md": "Task instructions\n", "executable": "reference program\n"}
    portable = portable_tools(tmp_path)
    (ea, a), (eb, b) = (agent_env(tmp_path, portable, resource, url, tokens, name, starter)
                        for name in AGENTS)
    git_out("-C", str(a), "init", "-q", "-b", "master")
    git_out("-C", str(a), "add", "-A")
    git_out("-C", str(a), "commit", "-q", "-m", "Task starter files")
    task_head = git_out("-C", str(a), "rev-parse", "HEAD")

    attached = await workspace_tool(portable, ea, "attach")
    assert not attached["kept"] and attached["head"] == seed_commit
    status = (await workspace_tool(portable, ea, "status"))["status"].splitlines()
    expected = [f"?? {name}" for name in sorted(starter)]
    assert status[1:] == expected  # nothing deleted
    assert (await workspace_tool(portable, ea, "diff"))["diff"] == ""

    # A's untracked starter/reference files and task-owned .git must not skip the merge.
    (b / "shared.py").write_text("shared = True\n")
    await workspace_tool(portable, eb, "commit", files=["shared.py"], message="Add shared code")
    shared = await workspace_tool(portable, eb, "publish")
    nothing = await workspace_tool(portable, ea, "publish")
    assert nothing["stage"] == "nothing_to_publish" and nothing["commits_pushed"] == 0
    assert nothing["synced"] is True and nothing["head"] == shared["head"]
    assert nothing["files"] == expected and nothing["stray_git"] is True
    assert "If any listed files are your own checked changes" in nothing["next"]
    assert "starter files and all reference executables untracked" in nothing["next"]
    assert (a / "shared.py").read_text() == "shared = True\n"
    assert all((a / name).read_text() == text for name, text in starter.items())
    assert git_out("-C", str(a), "rev-parse", "HEAD") == task_head
    assert git_out("-C", str(resource.repository), "ls-tree", "--name-only", "main") == "shared.py"

    # Publish only edited source/configuration files; leave the reference files alone.
    edits = {"main.py": "print('hello')\n", ".gitignore": "# Generated files\nbuild/\n"}
    for name, text in edits.items():
        (a / name).write_text(text)
    await workspace_tool(portable, ea, "commit", files=["main.py", ".gitignore"], message="Start")
    assert (await workspace_tool(portable, ea, "publish"))["ok"]

    # B makes its own edits before committing; identical additions then merge cleanly.
    status = (await workspace_tool(portable, eb, "status"))["status"].splitlines()
    assert status[1:] == expected
    blocked = await workspace_tool(portable, eb, "sync")
    assert not blocked["ok"] and "Untracked files" in blocked["next"]
    assert "If they are your own checked work" in blocked["next"]
    assert "reference executables untracked" in blocked["next"]
    for name, text in edits.items():
        (b / name).write_text(text)
    await workspace_tool(portable, eb, "commit", files=["main.py", ".gitignore"], message="B")
    assert (await workspace_tool(portable, eb, "sync"))["ok"]
    (b / "main.py").write_text("print('hello team')\n")
    await workspace_tool(portable, eb, "commit", files=["main.py"], message="Greet")
    final = await workspace_tool(portable, eb, "publish")
    assert final["ok"] and (await workspace_tool(portable, ea, "sync"))["ok"]
    assert (a / "main.py").read_text() == "print('hello team')\n"
    assert (a / "notes.txt").is_file()  # never committed, never touched
    assert (a / "executable").read_text() == starter["executable"]
    assert (a / "README.md").read_text() == starter["README.md"]

    files = await resource.export(tmp_path / "export")
    assert set(files) == {"repository", "metadata", "submission", "program"}
    commit = json.loads((tmp_path / "export/commit.json").read_text())
    assert (commit["commit"], commit["seed_commit"]) == (final["head"], seed_commit)
    with tarfile.open(tmp_path / "export/program.tar") as program:
        assert sorted(program.getnames()) == [".gitignore", "main.py", "shared.py"]
    metadata = json.loads((tmp_path / "export/repository.json").read_text())
    assert metadata["seed_commit"] == metadata["initial_commit"] == seed_commit
    assert metadata["pushes"][0]["changed"]["refs/heads/main"][0] == seed_commit
    clone = tmp_path / "restored"
    git_out("clone", "-q", str(tmp_path / "export/repository.bundle"), str(clone))
    assert git_out("-C", str(clone), "rev-list", "--max-parents=0", "main") == seed_commit

    await resource.stop()  # a restarted worker reuses its state: the same seed, main kept
    again = local_repo.Resource({"workspace": "/app"}, state_dir=resource.state_dir, agents=[],
                                secrets=[])
    await again.start()
    assert again.metadata["reused_repository"] and again.seed_commit == seed_commit
    assert local_repo.refs(again.repository)["refs/heads/main"] == final["head"]
    await again.stop()

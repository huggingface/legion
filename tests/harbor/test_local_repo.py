"""Exercise the portable tools against real Git; only container mounts are mapped to host paths."""

import asyncio
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

from harbor.utils.env import is_sensitive_env_key

from legion.harbor.builtin.resources import local_repo
from legion.harbor.tools.bundle import build_tool_bundle


def agent_env(resource, name, bundle):
    binding = resource.bind(name)
    mounts = {m["target"]: m["source"] for m in binding["mounts"]}
    return {
        "PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        **binding["env"],
        "LEGION_LOCAL_REPO_SOCKET": mounts[local_repo.SOCKET_TARGET],
        "GIT_SSH_COMMAND": f"{sys.executable} {mounts[local_repo.TRANSPORT_TARGET]}",
        "LEGION_TOOLS_MANIFEST": str(bundle / "manifest.json"),
    }


async def tool(bundle, env, name, *, ok=True, **args):
    proc = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-S", str(bundle / "bin/legion-tool"),
         "local_repo." + name, "--json", json.dumps(args)],
        env=env, capture_output=True, text=True, timeout=15, check=False,
    )
    if ok:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads(proc.stdout)
    assert proc.returncode != 0, proc.stdout
    return proc.stdout + proc.stderr


async def test_portable_tools_exchange_code_and_preserve_a_stale_publisher(tmp_path):
    resource = local_repo.Resource({}, state_dir=tmp_path / "state",
                                   agents=["agent-001", "agent-002"], secrets=[])
    await resource.start()
    try:
        tools_dir = Path(local_repo.__file__).parents[1] / "tools"
        bundle = build_tool_bundle(tools_dir, ["local_repo.*"], tmp_path / "tools.tar.gz")
        portable = tmp_path / "portable"
        with tarfile.open(bundle.archive) as archive:
            archive.extractall(portable, filter="data")
        a, b = (tmp_path / "a"), (tmp_path / "b")
        ea, eb = (agent_env(resource, n, portable) for n in ["agent-001", "agent-002"])
        for env, root in [(ea, a), (eb, b)]:
            await tool(portable, env, "clone", path=str(root))
        (a / "parser.py").write_text("def parse(): return 1\n")
        (a / "parser[1].py").write_text("requested = True\n")
        (a / "parser1.py").write_text("not_requested = True\n")
        first = await tool(portable, ea, "commit", path=str(a), files=["parser.py", "parser[1].py"],
                           message="Parser")
        assert "?? parser1.py" in (await tool(portable, ea, "status", path=str(a)))["status"]
        (a / "parser1.py").unlink()  # keep the later fast-forward exercise clean
        await tool(portable, ea, "publish", path=str(a))
        (b / "checks.py").write_text("assert 1 == 1\n")
        stale = await tool(portable, eb, "commit", path=str(b), files=["checks.py"], message="Checks")
        assert "Git failed" in await tool(portable, eb, "publish", ok=False, path=str(b))
        head = await asyncio.to_thread(
            subprocess.check_output,
            ["git", "-C", str(b), "rev-parse", "HEAD"], env=eb, text=True,
        )
        assert head.strip() == stale["commit"]
        assert (b / "checks.py").read_text() == "assert 1 == 1\n"
        await tool(portable, eb, "sync", ok=False, path=str(b))  # fetched, never reset a divergence
        await asyncio.to_thread(
            subprocess.run, ["git", "-C", str(b), "merge", "--no-edit", "origin/main"],
            env=eb, capture_output=True, check=True, timeout=15,
        )
        final = await tool(portable, eb, "publish", path=str(b))
        synced = await tool(portable, ea, "sync", path=str(a))
        assert synced["main"] == final["commit"]
        assert (a / "checks.py").exists() and (b / "parser.py").exists()
        assert (b / "parser[1].py").exists() and not (b / "parser1.py").exists()
        assert first["commit"] != final["commit"]
        artifacts = await resource.export(tmp_path / "export")
        assert set(artifacts) == {"repository", "metadata"}
        metadata = json.loads((tmp_path / "export/repository.json").read_text())
        assert metadata["main"] == final["commit"]
        assert [p["agent"] for p in metadata["pushes"]] == ["agent-001", "agent-002", "agent-002"]
        assert not metadata["pushes"][1]["changed"]
        # Shell Git is also available to agents: the server must enforce its policy.
        for refspec in (first["commit"] + ":refs/heads/main", "HEAD:refs/tags/forbidden",
                        ":refs/heads/main"):
            refused = await asyncio.to_thread(
                subprocess.run, ["git", "-C", str(a), "push", "--force", "origin", refspec],
                env=ea, capture_output=True, text=True, timeout=15, check=False,
            )
            assert refused.returncode != 0 and "remote rejected" in refused.stderr
        await resource.export(tmp_path / "policy-export")
        policy = json.loads((tmp_path / "policy-export/repository.json").read_text())
        assert policy["refs"] == metadata["refs"]
        assert len(policy["pushes"]) == len(metadata["pushes"]) + 3
        assert all(not push["changed"] for push in policy["pushes"][-3:])
        assert bundle.manifest["dependencies"] == {}
        assert bundle.manifest["system_dependencies"] == ["git"]
        assert not any(is_sensitive_env_key(k) for k in ea)
        assert not {"GIT_DIR", "GIT_WORK_TREE"} & ea.keys()
        await resource.remove(["agent-002"])
        await resource.add(["agent-002"])
        returned = agent_env(resource, "agent-002", portable)
        restored = await tool(portable, returned, "clone", path=str(tmp_path / "returned"))
        assert restored["commit"] == final["commit"]
    finally:
        await resource.stop()


SEED_ENV = {"GIT_AUTHOR_NAME": "seed", "GIT_AUTHOR_EMAIL": "seed@x.invalid", "GIT_COMMITTER_NAME": "seed",
            "GIT_COMMITTER_EMAIL": "seed@x.invalid", "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00",
            "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00"}


def git_out(*args, env=None):
    return subprocess.run(["git", *args], env={**os.environ, **SEED_ENV, **(env or {})},
                          capture_output=True, text=True, check=True, timeout=15).stdout.strip()


async def workspace_tool(bundle, env, name, **args):
    proc = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-S", str(bundle / "bin/legion-tool"), "local_workspace." + name, "--json", json.dumps(args)],
        env=env, capture_output=True, text=True, timeout=15, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


async def test_shared_workspace_edits_the_task_folder_and_exports_one_program(tmp_path):
    source = {"app.py": "def run(): return 0\n", "data.txt": "a\n"}
    seed = tmp_path / "seed"
    seed.mkdir()
    for name, text in source.items():
        (seed / name).write_text(text)
    git_out("-C", str(seed), "init", "-q", "-b", "main")
    git_out("-C", str(seed), "add", "-A")
    git_out("-C", str(seed), "commit", "-q", "-m", "Task source")
    seed_commit = git_out("-C", str(seed), "rev-parse", "HEAD")
    options = {"seed_repository": str(seed), "seed_commit": seed_commit, "workspace": "/app"}
    for bad in ({"workspace": "/app"}, {**options, "workspace": "app"}, {**options, "seed_commit": "abc"}):
        try:
            local_repo.Resource(bad, state_dir=tmp_path / "bad", agents=[], secrets=[])
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")
    wrong = local_repo.Resource({**options, "seed_commit": "0" * 40}, state_dir=tmp_path / "wrong",
                                agents=["agent-001"], secrets=[])
    try:
        await wrong.start()
    except ValueError as error:
        assert "not the prepared seed_commit" in str(error)
    else:
        raise AssertionError("a seed that differs from seed_commit was accepted")
    finally:
        await wrong.stop()

    readme = local_repo.Resource({}, state_dir=tmp_path / "reused", agents=["agent-001"], secrets=[])
    await readme.start()
    await readme.stop()
    reused = local_repo.Resource(options, state_dir=tmp_path / "reused", agents=["agent-001"], secrets=[])
    try:
        await reused.start()
    except ValueError as error:
        assert "not seed_commit" in str(error)
    else:
        raise AssertionError("a reused state from another start was accepted")
    finally:
        await reused.stop()

    resource = local_repo.Resource(options, state_dir=tmp_path / "state",
                                   agents=["agent-001", "agent-002"], secrets=[])
    await resource.start()
    try:
        tools_dir = Path(local_repo.__file__).parents[1] / "tools"
        bundle = build_tool_bundle(tools_dir, ["local_workspace.*"], tmp_path / "tools.tar.gz")
        assert bundle.manifest["setup"] == ["local_workspace.attach"]
        assert "setup" not in build_tool_bundle(tools_dir, ["local_repo.*"], tmp_path / "plain.tar.gz").manifest
        try:
            build_tool_bundle(tools_dir, ["local_workspace.status"], tmp_path / "narrow.tar.gz")
        except ValueError as error:
            assert "local_workspace.attach" in str(error)
        else:
            raise AssertionError("a selection without its setup tool was accepted")
        portable = tmp_path / "portable"
        with tarfile.open(bundle.archive) as archive:
            archive.extractall(portable, filter="data")
        envs, folders = {}, {}
        for name in ["agent-001", "agent-002"]:
            folder = tmp_path / name / "app"  # each agent's own untouched task folder ("/app")
            folder.mkdir(parents=True)
            for file, text in source.items():
                (folder / file).write_text(text)
            env = agent_env(resource, name, portable)
            assert env["LEGION_LOCAL_REPO_WORKSPACE"] == "/app"
            assert env["LEGION_LOCAL_REPO_GIT_DIR"] == local_repo.GIT_DIR_TARGET
            assert not {"GIT_DIR", "GIT_WORK_TREE"} & env.keys()  # plain git stays normal
            env.update(LEGION_LOCAL_REPO_WORKSPACE=str(folder),
                       LEGION_LOCAL_REPO_GIT_DIR=str(tmp_path / name / "team-git"))
            envs[name], folders[name] = env, folder
        a, b = folders["agent-001"], folders["agent-002"]
        ea, eb = envs["agent-001"], envs["agent-002"]
        git_out("-C", str(a), "init", "-q", "-b", "task")  # a task-owned .git the verifier may rely on
        git_out("-C", str(a), "commit", "-q", "--allow-empty", "-m", "task-owned")
        task_head = git_out("-C", str(a), "rev-parse", "HEAD")
        for env in (ea, eb):
            attached = await workspace_tool(portable, env, "attach")
            assert attached["head"] == seed_commit and not attached["kept"]
        assert (await workspace_tool(portable, ea, "attach"))["kept"]
        assert "##" in (await workspace_tool(portable, ea, "status"))["status"]

        (a / "app.py").write_text("def run(): return 1\n")  # edited in place, in the task folder
        await workspace_tool(portable, ea, "commit", files=["app.py"], message="Fix run")
        assert (await workspace_tool(portable, ea, "publish"))["ok"]
        (b / "data.txt").write_text("b\n")
        await workspace_tool(portable, eb, "commit", files=["data.txt"], message="Data")
        published = await workspace_tool(portable, eb, "publish")  # merges A's work first
        assert published["ok"]
        assert (b / "app.py").read_text() == "def run(): return 1\n"
        assert (await workspace_tool(portable, ea, "sync"))["ok"]
        assert (a / "data.txt").read_text() == "b\n"
        assert git_out("-C", str(a), "rev-parse", "HEAD") == task_head  # task-owned .git untouched
        other = tmp_path / "unrelated"  # e.g. a repo the task's own tests create
        other.mkdir()
        await asyncio.to_thread(subprocess.run, ["git", "-C", str(other), "init", "-q"], env=ea, check=True, timeout=15)
        assert (other / ".git").is_dir()
        assert (await workspace_tool(portable, ea, "status"))["log"]  # team checkout unaffected

        (a / "data.txt").write_text("from a\n")  # both edit the same line: a real conflict
        await workspace_tool(portable, ea, "commit", files=["data.txt"], message="A data")
        assert (await workspace_tool(portable, ea, "publish"))["ok"]
        (b / "data.txt").write_text("from b\n")
        await workspace_tool(portable, eb, "commit", files=["data.txt"], message="B data")
        conflict = await workspace_tool(portable, eb, "publish")
        assert not conflict["ok"] and conflict["stage"] == "merge"
        assert "<<<<<<<" in (b / "data.txt").read_text()
        (b / "data.txt").write_text("from a and b\n")
        await workspace_tool(portable, eb, "commit", files=["data.txt"], message="Merge both")
        published = await workspace_tool(portable, eb, "publish")
        assert published["ok"]

        (a / "app.py").write_text("broken = True\n")  # an individual workspace that differs from main
        await resource.export(tmp_path / "export")
        commit = json.loads((tmp_path / "export/commit.json").read_text())
        assert commit["commit"] == published["head"] and commit["seed_commit"] == seed_commit
        with tarfile.open(tmp_path / "export/program.tar") as program:
            files = {m.name: program.extractfile(m).read().decode() for m in program.getmembers() if m.isfile()}
        assert files == {"app.py": "def run(): return 1\n", "data.txt": "from a and b\n"}
        assert not any(is_sensitive_env_key(k) for k in ea)
    finally:
        await resource.stop()

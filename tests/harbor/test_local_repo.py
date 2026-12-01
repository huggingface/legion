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

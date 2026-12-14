"""Install the same selected tool bundle for any native installed Harbor agent."""

import asyncio

from harbor.trial.hooks import TrialEvent

from ..envs import HFSandbox

TOOLS_ROOT = "/opt/legion-tools"
# sbx-server 0.9 runs even setup as an unprivileged user, with ~/.local/bin on PATH.
SANDBOX_TOOLS_ROOT = "/sbx/home/legion-tools"
TOOLS_MANIFEST = f"{TOOLS_ROOT}/manifest.json"
SANDBOX_TOOLS_MANIFEST = f"{SANDBOX_TOOLS_ROOT}/manifest.json"


def attach_tool_setup(trial, bundle):
    prepared = False

    async def prepare_tools(event):
        nonlocal prepared
        if prepared:
            return
        async with asyncio.timeout(180):
            environment = trial.agent_environment
            agent = trial.agent
            await agent.ensure_system_dependencies(environment, ("python3",))
            sandbox = isinstance(environment, HFSandbox)
            root = SANDBOX_TOOLS_ROOT if sandbox else TOOLS_ROOT
            bindir = "/sbx/home/.local/bin" if sandbox else "/usr/local/bin"
            await environment.upload_file(bundle.archive, f"{root}.tar.gz")
            await agent.exec_as_root(
                environment,
                f"mkdir -p {root} {bindir} && python3 -m tarfile -e {root}.tar.gz {root} "
                f"&& chmod -R a+rX {root} "
                f"&& ln -sf {root}/bin/legion-tool {bindir}/legion-tool",
                timeout_sec=60,
            )
            await agent.exec_as_agent(
                environment, "legion-tool --list", env=agent.extra_env, timeout_sec=30
            )
        prepared = True

    trial.add_hook(TrialEvent.AGENT_START, prepare_tools)

"""Install the same selected tool bundle for any native installed Harbor agent."""

import asyncio

from harbor.trial.hooks import TrialEvent

TOOLS_ROOT = "/opt/legion-tools"
TOOLS_MANIFEST = f"{TOOLS_ROOT}/manifest.json"


def attach_tool_setup(trial, bundle):
    prepared = False

    async def prepare_tools(event):
        nonlocal prepared
        if prepared:
            return
        async with asyncio.timeout(180):
            environment = trial.agent_environment
            agent = trial.agent
            dependencies = ("python3", *bundle.manifest.get("system_dependencies", ()))
            await agent.ensure_system_dependencies(environment, dependencies)
            await environment.upload_file(bundle.archive, "/opt/legion-tools.tar.gz")
            await agent.exec_as_root(
                environment,
                f"mkdir -p {TOOLS_ROOT} && python3 -m tarfile -e /opt/legion-tools.tar.gz {TOOLS_ROOT} "
                f"&& chmod -R a+rX {TOOLS_ROOT} "
                f"&& ln -sf {TOOLS_ROOT}/bin/legion-tool /usr/local/bin/legion-tool",
                timeout_sec=60,
            )
            await agent.exec_as_agent(
                environment, "legion-tool --list", env=agent.extra_env, timeout_sec=30
            )
        prepared = True

    trial.add_hook(TrialEvent.AGENT_START, prepare_tools)

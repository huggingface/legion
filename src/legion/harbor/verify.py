"""How long Harbor may take to grade a Trial once its agent is done, from the task's own
`task.toml` and the Trial's overrides, as Harbor resolves them (`verify_seconds`).

A worker's drain and unassign give each Trial that long before cancelling it unverified, and
every outer timer sized from it (drain windows, a local run's stop grace, an emptied worker's
retirement) covers it: a task whose `[verifier] timeout_sec` plain `harbor run` honours is graded
under legion too. The compile step records it for the run (`HarborSpec.verify_wait`, and the part
in the agent's own environment, `HarborSpec.agent_env_wait`); a worker computes it again from
each Trial's task.
"""

from harbor.models.task.config import TaskConfig
from harbor.models.task.verifier_mode import (
    VerifierEnvironmentMode,
    resolve_step_verifier_mode,
    resolve_task_verifier_mode,
)
from harbor.models.trial.config import TrialConfig

# s for Harbor's own work around a verify pass that no task value bounds: downloading the
# agent's logs and artifacts, uploading them to a separate verifier, stopping its containers
VERIFY_MARGIN = 60.0


def _resolve(trial: TrialConfig, base: float, multiplier: float | None,
             most: float | None = None) -> float:
    """Harbor's Trial._resolve_timeout_sec: the base, capped, times the multiplier."""
    factor = multiplier if multiplier is not None else trial.timeout_multiplier
    return min(base, most or float("inf")) * factor


def verify_seconds(task: TaskConfig, trial: TrialConfig | None = None, *,
                   agent_env: bool = False) -> float:
    """Seconds Harbor may take, after the agent's run, to grade a Trial of `task`: for each
    verify pass (one, or one per step), its `[[verifier.collect]]` hooks, in
    environment_mode "separate" the verifier container's start (bounded by
    `[environment] build_timeout_sec`), and the verifier's `timeout_sec`, with the Trial's
    overrides, caps and multipliers (with verification disabled, the collect hooks only); plus
    VERIFY_MARGIN. `agent_env`: only what the agent's environment stays up for (Harbor stops it
    before the last pass's separate verifier), what the agent's sandbox must outlive."""
    trial = trial or TrialConfig(task={"path": "."})
    build = _resolve(trial, task.environment.build_timeout_sec,
                     trial.environment_build_timeout_multiplier)
    passes = [(s.verifier, resolve_step_verifier_mode(task, s), s.verifier.collect)
              for s in task.steps or ()] or [(task.verifier, resolve_task_verifier_mode(task), [])]
    total = VERIFY_MARGIN
    for n, (verifier, mode, collect) in enumerate(passes, 1):
        hooks = [*task.verifier.collect, *collect]  # collect hooks run unscaled, and also
        total += sum(h.timeout_sec for h in hooks)  # when verification is disabled
        # Harbor stops the agent's environment before a separate verifier only on the last
        # pass: an earlier step's runs while it is still up
        last_separate = n == len(passes) and mode == VerifierEnvironmentMode.SEPARATE
        if trial.verifier.disable or (agent_env and last_separate):
            continue
        timeout = _resolve(trial, trial.verifier.override_timeout_sec or verifier.timeout_sec,
                           trial.verifier_timeout_multiplier, trial.verifier.max_timeout_sec)
        total += timeout + (build if mode == VerifierEnvironmentMode.SEPARATE else 0.0)
    return total

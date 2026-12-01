"""How long a Trial's grading may take (legion.harbor.verify) and the drain window sized from it."""

import pytest
from harbor.models.task.config import TaskConfig
from harbor.models.trial.config import TrialConfig

from legion.harbor.verify import VERIFY_MARGIN, verify_seconds
from legion.models import DRAIN_HEADROOM_S

from ..conftest import HARBOR, make_spec

SEPARATE = """
[environment]
build_timeout_sec = 300

[verifier]
environment_mode = "separate"
timeout_sec = 900

[[verifier.collect]]
command = "cp /app/answer.md /logs/artifacts/"
timeout_sec = 30
"""


@pytest.mark.parametrize(("toml", "trial", "seconds"), [
    ("", {}, 600),  # nothing declared: Harbor's own default verifier timeout
    ("[verifier]\ntimeout_sec = 900\n", {}, 900),  # shared: the verifier alone
    (SEPARATE, {}, 30 + 300 + 900),  # collect hooks, the verifier's container start, the verifier
    (SEPARATE, {"verifier_timeout_multiplier": 2, "environment_build_timeout_multiplier": 0.5},
     30 + 150 + 1800),  # the Trial's multipliers, as Harbor applies them
    (SEPARATE, {"verifier": {"override_timeout_sec": 120}}, 30 + 300 + 120),
    (SEPARATE, {"verifier": {"max_timeout_sec": 600}}, 30 + 300 + 600),
    (SEPARATE, {"verifier": {"disable": True}}, 30),  # Harbor still runs the collect hooks
])
def test_verify_seconds_follows_the_task_and_the_trial(toml, trial, seconds):
    config = TrialConfig(task={"path": "."}, **trial)
    assert verify_seconds(TaskConfig.model_validate_toml(toml), config) == seconds + VERIFY_MARGIN


@pytest.mark.parametrize(("toml", "seconds"), [
    ("[verifier]\ntimeout_sec = 900\n", 900),  # shared: the verifier runs in the agent's env
    (SEPARATE, 30),  # separate: only the collect hooks run there
])
def test_the_grading_in_the_agents_own_environment(toml, seconds):
    task = TaskConfig.model_validate_toml(toml)
    assert verify_seconds(task, agent_env=True) == seconds + VERIFY_MARGIN


def test_a_multi_step_tasks_agent_env_keeps_earlier_separate_verifiers():
    """Harbor stops the agent's environment only before the last step's separate verifier."""
    task = TaskConfig.model_validate_toml("""
[[steps]]
name = "one"
[steps.verifier]
timeout_sec = 100
environment_mode = "separate"

[[steps]]
name = "two"
[steps.verifier]
timeout_sec = 200
environment_mode = "separate"
""")
    assert verify_seconds(task, agent_env=True) == 100 + 600 + VERIFY_MARGIN


def test_verify_seconds_adds_up_a_multi_step_tasks_passes():
    task = TaskConfig.model_validate_toml("""
[[steps]]
name = "one"
[steps.verifier]
timeout_sec = 100

[[steps]]
name = "two"
[steps.verifier]
timeout_sec = 200
environment_mode = "separate"
""")
    assert verify_seconds(task) == 100 + 200 + 600 + VERIFY_MARGIN  # two's container: 600 s default


@pytest.mark.parametrize(("verify_wait", "window", "drain"), [
    (None, "10m", 600),  # not read from the task: drain_window as set
    (None, "1m", 60),
    (1560.0, "10m", 1560 + DRAIN_HEADROOM_S),  # a long verifier: the window grows to cover it
    (60.0, "1h", 3600),
])
def test_drain_window_covers_the_tasks_verify_wait(verify_wait, window, drain):
    harbor = {**HARBOR, "task": {**HARBOR["task"], "verify_wait": verify_wait}}
    ts = make_spec(w={"drain_window": window, "harbor": harbor}).types["w"]
    assert ts.drain_seconds == drain


def test_a_drain_widened_past_the_worker_lifetime_is_refused():
    """A worker would drain as it starts and relaunch forever: refused, naming the knobs."""
    harbor = {**HARBOR, "task": {**HARBOR["task"], "verify_wait": 1560.0}}
    with pytest.raises(ValueError, match="worker_lifetime \\(30m\\) must be longer.*1560 s"):
        make_spec(w={"worker_lifetime": "30m", "lifetime_jitter": "0s", "harbor": harbor})
    make_spec(w={"worker_lifetime": "1h", "harbor": harbor})  # 31 min of drain fits
    make_spec(w={"worker_lifetime": "5m", "drain_window": "10m"})  # as set: not widened, kept

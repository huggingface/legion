from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.trial.hooks import TrialEvent

from legion.harbor.harnesses.pi import HF_CHAT_EXTENSION, PI_CONFIG_DIR, attach_pi_setup
from legion.models import Inference


def make_trial():
    hooks = {}
    return SimpleNamespace(
        agent=SimpleNamespace(exec_as_agent=AsyncMock()),
        agent_environment=object(),
        add_hook=lambda event, callback: hooks.setdefault(event, callback),
        hooks=hooks,
    )


async def test_hf_reasoning_installs_extension_once():
    trial = make_trial()
    attach_pi_setup(trial, Inference(reasoning_effort="low"))
    prepare = trial.hooks[TrialEvent.AGENT_START]
    await prepare(None)
    await prepare(None)
    trial.agent.exec_as_agent.assert_awaited_once()
    args, kwargs = trial.agent.exec_as_agent.call_args
    assert args[0] is trial.agent_environment
    assert f"{PI_CONFIG_DIR}/extensions/legion-hf.js" in args[1]
    assert HF_CHAT_EXTENSION in args[1]
    assert kwargs["timeout_sec"] == 30


async def test_setup_failure_propagates():
    trial = make_trial()
    attach_pi_setup(trial, Inference(reasoning_effort="low"))
    trial.agent.exec_as_agent.side_effect = RuntimeError("setup failed")
    prepare = trial.hooks[TrialEvent.AGENT_START]
    with pytest.raises(RuntimeError, match="setup failed"):
        await prepare(None)
    trial.agent.exec_as_agent.assert_awaited_once()


@pytest.mark.parametrize(
    "overrides",
    [
        {"reasoning_effort": None},
        {"reasoning_effort": "off"},
        {"urls": ["https://api.example.com/v1"]},
        {"urls": ["https://router.huggingface.co.example.com/v1"]},
    ],
)
def test_other_connections_need_no_extension(overrides):
    trial = make_trial()
    inference = Inference(**{"reasoning_effort": "low", **overrides})
    attach_pi_setup(trial, inference)
    assert not trial.hooks


@pytest.mark.parametrize("recovered", [False, True])
def test_terminal_pi_error_ignores_noise_and_recovered_errors(tmp_path, recovered):
    import json

    from legion.harbor.harnesses.pi import terminal_pi_error

    path = tmp_path / "pi.txt"
    events = [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "Connection error.",
            },
        }
    ]
    if recovered:
        events.append(
            {
                "type": "message_end",
                "message": {"role": "assistant", "stopReason": "stop", "content": []},
            }
        )
    path.write_text("console noise\n[]\n" + "\n".join(map(json.dumps, events)))
    assert terminal_pi_error(path) == (None if recovered else "Connection error.")


@pytest.mark.parametrize(
    "completed,expected", [(1, "This operation was aborted"), (2, None)]
)
def test_only_expected_turn_budget_abort_is_normal(tmp_path, completed, expected):
    import json

    from legion.harbor.harnesses.pi import terminal_pi_error

    path = tmp_path / "pi.txt"
    events = [{"type": "turn_end"}] * completed + [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [],
                "stopReason": "error",
                "errorMessage": "This operation was aborted",
            },
        }
    ]
    path.write_text("\n".join(map(json.dumps, events)))
    assert terminal_pi_error(path, max_turns=2) == expected
    assert terminal_pi_error(path) == "This operation was aborted"


def test_output_budget_extension_and_terminal_pi_error(tmp_path):
    import json
    import shutil
    import subprocess

    from legion.harbor.harnesses.pi import (
        build_output_budget_extension,
        pi_output_capped,
        terminal_pi_error,
    )

    js = build_output_budget_extension(1000)
    assert "const budget = 1000;" in js and "ctx.abort()" in js
    if shutil.which("node"):
        ext = tmp_path / "ext.mjs"
        ext.write_text(js)
        r = subprocess.run(["node", "--check", str(ext)], check=False, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    path = tmp_path / "pi.txt"
    events = [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "step 1"}],
                "usage": {"input": 50, "output": 1000},
            },
        },
        {"type": "turn_end"},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [],
                "stopReason": "error",
                "errorMessage": "This operation was aborted",
            },
        },
    ]
    path.write_text("\n".join(map(json.dumps, events)))
    assert terminal_pi_error(path, max_output_tokens=1000) is None
    assert pi_output_capped(path, max_output_tokens=1000) is True
    assert terminal_pi_error(path, max_output_tokens=1001) == "This operation was aborted"
    assert pi_output_capped(path, max_output_tokens=1001) is False

"""ProgramBench launch validation and compilation of timeout recovery settings."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from legion.cli import app
from legion.harbor.spec import Loop, Spec, compile_spec

ROOT = Path(__file__).resolve().parents[2] / "experiments/programbench"


@pytest.mark.parametrize("filename", ["team.yaml", "serial.yaml"])
def test_programbench_dry_run_compiles_recovery(filename):
    path = ROOT / filename
    result = CliRunner().invoke(app, ["launch", str(path), "--dry-run", "--json"],
                                env={"LEGION_RUN_DIR": None, "LEGION_URL": None})
    assert result.exit_code == 0, result.output
    spec = Spec.load(path, data=json.loads(result.stdout))
    ts = compile_spec(spec, {"repo": "example", "selector": "task",
                             "revision": spec.task.revision}).types["agent"]
    assert spec.loop.resume_prompt.startswith("Your previous turn was interrupted.")
    assert ts.resume_prompt == spec.loop.resume_prompt
    assert ts.max_nudges == spec.loop.max_nudges == 12
    assert ts.turn_timeout == "30m"
    assert "max_nudges" not in ts.loop.model_dump()  # belongs to the controller's type
    if filename == "team.yaml":
        assert (ts.loop.wake.max, ts.loop.wake.window) == (6, "1h")
        assert "no-op status or heartbeat" in ts.loop.prompt
        assert "no-op status or heartbeat" in ts.resume_prompt


@pytest.mark.parametrize("max_nudges", [-1, 1.5, True])
def test_recovery_limit_requires_a_nonnegative_integer(max_nudges):
    with pytest.raises(ValueError, match="max_nudges"):
        Loop.model_validate({"prompt": "work", "max_nudges": max_nudges})

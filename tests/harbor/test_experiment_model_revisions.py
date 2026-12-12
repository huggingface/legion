"""Model revision defaults and checkpoint overrides in experiment entry points."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from legion.cli import app
from legion.controller.hf_jobs_servers import vllm_command
from legion.harbor.spec import Spec
from legion.sweep import make_plan

ROOT = Path(__file__).resolve().parents[2] / "experiments"
SPECS = sorted(
    path for path in ROOT.rglob("*.yaml")
    if isinstance(data := yaml.safe_load(path.read_text()), dict)
    and str(data.get("model", "")).startswith("Qwen/")
    and "hf_router" not in data.get("inference", {})
)


@pytest.mark.parametrize("path", SPECS, ids=lambda path: str(path.relative_to(ROOT)))
def test_self_hosted_hub_revision_and_launch(path):
    env = {"TASK_ID": "example", "BOARD_SPACE": "test-board", "BUCKET_ID": "example/evals",
           "SERVER_URL": "https://example.com/v1", "MODEL_REVISION": None,
           "LEGION_RUN_DIR": None, "LEGION_URL": None}
    result = CliRunner().invoke(app, ["launch", str(path), "--dry-run"], env=env)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["inference"]["revision"] == "main"
    spec = Spec.load(path, env={**{k: v for k, v in env.items() if v is not None},
                                "MODEL_REVISION": "sft-step-96"})
    assert spec.inference.revision == "sft-step-96"
    if spec.inference.hf_jobs:
        command = vllm_command(spec.model, spec.inference.hf_jobs, spec.inference.max_working,
                               1, spec.inference.revision)
        assert command[command.index("--revision") + 1] == "sft-step-96"
        assert command[command.index("--tokenizer-revision") + 1] == "sft-step-96"


def test_aggregation_sweep_pins_self_hosted_model(monkeypatch):
    for key, value in {"SLURM_PARTITION": "cpu", "BUCKET_ID": "example/evals",
                       "VLLM_URL": "https://example.com/v1"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("MODEL_REVISION", raising=False)
    plan = make_plan(ROOT / "s3-aggregation/sweep.yaml")
    assert all(cell.spec.inference.revision == "main" for cell in plan.cells)
    monkeypatch.setenv("MODEL_REVISION", "sft-step-96")
    plan = make_plan(ROOT / "s3-aggregation/sweep.yaml")
    assert all(cell.spec.inference.revision == "sft-step-96" for cell in plan.cells)

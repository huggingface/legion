"""Experiment specs on Qwen/Qwen3.5-9B pin the model card's non-thinking sampling.

The model repo has no generation_config.json, so these values are set in each spec.
"""

from pathlib import Path

import pytest
import yaml

from legion.harbor.spec import Spec, compile_spec
from legion.sweep import make_plan

ROOT = Path(__file__).resolve().parents[2] / "experiments"
MODEL = "Qwen/Qwen3.5-9B"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 40}
EXPECTED = {f"{exp}/{mode}.yaml" for exp in ("aops-math", "escape-room", "s3-maze", "smallmath")
            for mode in ("parallel", "serial", "team")}


def _qwen_specs() -> list[str]:
    found = []
    for path in sorted(ROOT.glob("*/*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("model") == MODEL:
            found.append(path.relative_to(ROOT).as_posix())
    return found


QWEN_SPECS = _qwen_specs()


def _sampling(inference) -> dict:
    return {field: getattr(inference, field) for field in SAMPLING}


def test_qwen_specs_found():
    assert EXPECTED <= set(QWEN_SPECS)


@pytest.mark.parametrize("relpath", QWEN_SPECS)
def test_spec_sets_sampling(relpath, monkeypatch):
    monkeypatch.setenv("SERVER_URL", "http://model.example/v1")
    spec = Spec.load(ROOT / relpath)
    assert spec.model == MODEL
    assert _sampling(spec.inference) == SAMPLING
    swarm = compile_spec(spec, {"repo": spec.task.repo, "selector": spec.task.selector,
                                "revision": spec.task.revision})
    assert _sampling(swarm.inference) == SAMPLING
    for agent_type in swarm.types.values():
        assert _sampling(agent_type.resolved_model.inference) == SAMPLING


@pytest.mark.parametrize("relpath", sorted({
    path.relative_to(ROOT).as_posix() for path in ROOT.glob("*/sweep*.yaml")
    if (path.parent / yaml.safe_load(path.read_text(encoding="utf-8"))["spec"]).relative_to(ROOT).as_posix()
    in QWEN_SPECS
}))
def test_sweep_keeps_sampling(relpath, monkeypatch):
    for key, value in {"SERVER_URL": "http://model.example/v1", "SLURM_PARTITION": "cpu",
                       "BUCKET_ID": "example/results"}.items():
        monkeypatch.setenv(key, value)
    plan = make_plan(ROOT / relpath)
    assert plan.cells
    assert all(_sampling(cell.spec.inference) == SAMPLING for cell in plan.cells)

"""Offline checks for the math experiment server configurations."""

import json
from pathlib import Path

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from legion.cli import app
from legion.controller.hf_jobs_servers import vllm_command
from legion.controller.inference import pin_sampling
from legion.harbor.spec import Spec, compile_spec
from legion.models import max_tokens_error, parse_duration
from legion.selector_config import for_run
from legion.sweep import make_plan
from legion.worker.agents import VERIFY_WAIT

ROOT = Path(__file__).resolve().parents[2] / "experiments"
BENCHMARKS = {
    "imo-answerbench": "40d9d407c8b5e4b62c6b2047e21c807214f2a068",
    "imo-proofbench": "706935f0f3421427ede77f9bc47dc2d2b706f7de",
}


def load_with_flags(path, env, *flags):
    result = CliRunner().invoke(app, ["launch", str(path), "--dry-run", "--json", *flags], env={"LEGION_RUN_DIR": None, "LEGION_URL": None, **env})
    assert result.exit_code == 0, result.output
    return Spec.load(path, data=json.loads(result.stdout))


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
@pytest.mark.parametrize("filename", ["team.yaml", "hf-jobs-nothink.yaml", "hf-jobs-thinking.yaml"])
def test_math_spec(name, revision, filename):
    path = ROOT / name / filename
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1"}
    if filename != "team.yaml":
        env["BOARD_SPACE"] = "test-board"
    spec = Spec.load(path, env=env)
    assert spec.task.revision == revision
    assert spec.workers.turn_timeout == ("30m" if filename == "hf-jobs-thinking.yaml" else "6m")
    assert spec.limits.run_timeout_seconds == (5400 if filename == "hf-jobs-thinking.yaml" else 2400)
    assert spec.team_file == path.parent / "team.md"
    board = spec.resources["message_board"]
    assert board["wake"] == ["mention", "thread", "channel"]
    if filename == "team.yaml":
        assert spec.environment.backend == "podman"
        assert board == {"channels": ["general"], "wake": ["mention", "thread", "channel"],
                         "rules": {"max_len": 2000, "min_post_gap": "5s", "max_posts": 40,
                                   "max_channels": 1}}
    else:
        assert board["space_id"] == "test-board" and board["private"] is False
        assert spec.environment.backend == "hf-sandbox"
    assert spec.tools == ["message_board.post", "message_board.read", "message_board.wait"]
    assert spec.loop.every == "24h" and spec.loop.notices is True
    assert spec.loop.on == ["message_board.channel", "message_board.mention", "message_board.thread"]
    assert spec.loop.wake.min_gap == "20s" and spec.loop.wake.max is None
    assert spec.loop.while_.until == "30m" and spec.loop.while_.max_rounds == 100
    expected_until_from = "first_turn" if filename == "team.yaml" else "launch"
    budget_65k = filename == "hf-jobs-thinking.yaml"
    expected_loop_tokens = expected_tokens = 65536 if budget_65k else 32768
    assert spec.inference.max_tokens == expected_tokens
    effort, template = {
        "team.yaml": ("off", {"enable_thinking": False}),
        "hf-jobs-nothink.yaml": ("off", {"enable_thinking": False}),
        "hf-jobs-thinking.yaml": ("xhigh", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
    }[filename]
    assert spec.inference.reasoning_effort == effort
    assert spec.loop.while_.until_from == expected_until_from and spec.loop.while_.quiet == "90s"
    assert spec.loop.while_.agent_output_tokens == expected_loop_tokens
    artifact = "/app/proof.md" if name == "imo-proofbench" else "/app/answer.txt"
    assert artifact in spec.loop.final.prompt
    compiled = compile_spec(spec, {"repo": "example", "selector": "example", "revision": revision})
    assert compiled.inference.max_tokens == expected_tokens
    assert compiled.types["agent"].resolved_model.inference.thinking_template_kwargs() == template
    assert "LEGION_RESULTS_DIR" not in compiled.types["agent"].env
    assert compiled.types["agent"].loop.every == "24h"
    assert compiled.types["agent"].loop.on == spec.loop.on
    assert compiled.types["agent"].loop.while_.until_from == expected_until_from
    assert compiled.types["agent"].loop.while_.quiet == "90s"
    assert compiled.types["agent"].loop.while_.agent_output_tokens == expected_loop_tokens
    assert compiled.types["agent"].loop.final.prompt == spec.loop.final.prompt
    if filename == "team.yaml":
        assert spec.inference.urls == ["https://example.com/v1"]
        assert spec.inference.api_format == "vllm_chat_completions"
        return
    command = vllm_command(spec.model, spec.inference.hf_jobs, spec.inference.max_working, 1)
    expected = ["vllm", "serve", "Qwen/Qwen3.8-27B", "--host", "0.0.0.0", "--port", "8000",
                "--served-model-name", "Qwen/Qwen3.8-27B", "--enable-auto-tool-choice",
                "--tool-call-parser", "qwen3_coder"]
    if filename == "hf-jobs-thinking.yaml":
        expected += ["--reasoning-parser", "qwen3"]
        assert spec.inference.reasoning_effort == "xhigh"
        job_timeout = parse_duration(compiled.inference.hf_jobs.timeout).total_seconds()
        startup = parse_duration(spec.inference.hf_jobs.startup_timeout).total_seconds()
        loop_duration = parse_duration(spec.loop.while_.until).total_seconds()
        turn_timeout = parse_duration(spec.workers.turn_timeout).total_seconds()
        assert job_timeout == 135 * 60
        assert job_timeout >= startup + loop_duration + 2 * turn_timeout
    expected += ["--tensor-parallel-size", "1", "--max-num-seqs", "4",
                 "--max-model-len", "131072"]
    if filename == "hf-jobs-nothink.yaml":
        expected += ["--default-chat-template-kwargs", '{"enable_thinking": false}']
    assert max_tokens_error(spec.inference.max_tokens, 131072) is None
    assert command == expected


@pytest.mark.parametrize("name", BENCHMARKS)
@pytest.mark.parametrize("filename", ["team.yaml", "solo.yaml"])
def test_shared_server_for_different_tasks(name, filename):
    path = ROOT / name / filename
    base = {"BOARD_SPACE": "test-board", "SERVER_URL": "https://example.com/v1"}
    first = load_with_flags(path, {**base, "TASK_ID": "task-one"}, "--inference.reasoning_effort", "xhigh")
    second = load_with_flags(path, {**base, "TASK_ID": "task-two"}, "--inference.reasoning_effort", "xhigh")
    assert first.task.selector != second.task.selector
    for spec in (first, second):
        swarm = compile_spec(spec, {"repo": "example", "selector": spec.task.selector,
                                    "revision": BENCHMARKS[name]})
        assert swarm.inference.urls == ["https://example.com/v1"]
        assert swarm.inference.reasoning_effort == "xhigh"
        assert swarm.types["agent"].resolved_model.inference.thinking_template_kwargs() == {
            "enable_thinking": True, "reasoning_effort": "xhigh",
        }


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
@pytest.mark.parametrize("filename", ["solo.yaml", "hf-jobs-solo-nothink.yaml"])
def test_solo_math_spec(name, revision, filename):
    path = ROOT / name / filename
    spec = Spec.load(path, env={"TASK_ID": "example", "SERVER_URL": "https://example.com/v1"})
    assert spec.task.revision == revision
    assert spec.agents.count == 1 and spec.workers.agents_per_worker == 1
    assert spec.workers.turn_timeout == "30m" and spec.limits.run_timeout_seconds == 2400
    assert spec.team_file is None and "message_board" not in spec.resources
    assert spec.loop is None
    assert spec.environment.backend == ("podman" if filename == "solo.yaml" else "hf-sandbox")
    expected_tokens = 32768
    assert spec.inference.max_tokens == expected_tokens
    assert spec.inference.reasoning_effort == "off"
    compiled = compile_spec(spec, {"repo": "example", "selector": "example", "revision": revision})
    assert compiled.inference.max_tokens == expected_tokens
    assert compiled.types["agent"].resolved_model.inference.thinking_template_kwargs() == {"enable_thinking": False}
    assert "LEGION_RESULTS_DIR" not in compiled.types["agent"].env
    assert compiled.types["agent"].replicas == 1
    assert compiled.types["agent"].turn_timeout == "30m"
    assert compiled.types["agent"].loop is None
    if filename == "solo.yaml":
        assert spec.inference.urls == ["https://example.com/v1"]
        assert compiled.inference.hf_jobs is None
        assert compiled.inference.api_format == "vllm_chat_completions"
    else:
        assert spec.inference.max_working == 1
        job_timeout = parse_duration(compiled.inference.hf_jobs.timeout).total_seconds()
        startup = parse_duration(spec.inference.hf_jobs.startup_timeout).total_seconds()
        turn_timeout = parse_duration(spec.workers.turn_timeout).total_seconds()
        assert job_timeout == 85 * 60
        assert job_timeout >= startup + turn_timeout + VERIFY_WAIT
        assert max_tokens_error(spec.inference.max_tokens, 131072) is None
        assert vllm_command(spec.model, spec.inference.hf_jobs, 1, 1) == [
            "vllm", "serve", "Qwen/Qwen3.8-27B", "--host", "0.0.0.0", "--port", "8000",
            "--served-model-name", "Qwen/Qwen3.8-27B", "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder", "--tensor-parallel-size", "1",
            "--max-num-seqs", "1", "--max-model-len", "131072",
            "--default-chat-template-kwargs", '{"enable_thinking": false}',
        ]


@pytest.mark.parametrize("effort,expected", [
    ([], {"enable_thinking": False}),
    (["--inference.reasoning_effort", "on"], {"enable_thinking": True}),
])
def test_aops_reasoning_policy(effort, expected):
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1"}
    spec = load_with_flags(ROOT / "aops-math/team.yaml", env, *effort)
    swarm = compile_spec(spec, {"repo": "example", "selector": "example", "revision": spec.task.revision})
    assert swarm.types["agent"].loop.final.agent_output_tokens == 2048
    assert swarm.types["agent"].resolved_model.inference.thinking_template_kwargs() == expected


@pytest.mark.parametrize("name,revision", BENCHMARKS.items())
@pytest.mark.parametrize("override,expected", [(None, "6m"), ("30m", "30m")])
def test_shared_team_turn_timeout(name, revision, override, expected):
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1"}
    flags = ["--workers.turn_timeout", override] if override else []
    spec = load_with_flags(ROOT / name / "team.yaml", env, *flags)
    swarm = compile_spec(spec, {"repo": "example", "selector": "example", "revision": revision})
    assert spec.workers.turn_timeout == expected
    assert swarm.types["agent"].turn_timeout == expected


@pytest.mark.parametrize("name", BENCHMARKS)
def test_agent_output_tokens_override_and_no_custom_scorers(name):
    env = {"TASK_ID": "example", "SERVER_URL": "https://example.com/v1",
           "BOARD_SPACE": "test-board"}
    spec = load_with_flags(ROOT / name / "team.yaml", env, "--loop.while.agent_output_tokens", "131072",
                           "--inference.max_tokens", "49152")
    assert spec.loop.while_.agent_output_tokens == 131072
    assert spec.inference.max_tokens == 49152
    solo = load_with_flags(ROOT / name / "solo.yaml", env, "--inference.max_tokens", "49152")
    assert solo.inference.max_tokens == 49152
    assert load_with_flags(ROOT / name / "hf-jobs-thinking.yaml", env,
                           "--inference.max_tokens", "81920").inference.max_tokens == 81920
    assert not (ROOT / name / "score.py").exists()
    assert not (ROOT / "math_eval_common.py").exists()
    assert not (ROOT / "qed-nano-prompts").exists()
    readme = (ROOT / name / "README.md").read_text(encoding="utf-8")
    assert "score.py" not in readme
    assert "math_eval_common.py" not in readme


def test_aops_smallmath_parity_and_full_task_list():
    aops, small = ROOT / "aops-math", ROOT / "smallmath"
    assert (aops / "team.md").read_text() == (small / "team.md").read_text()
    for mode, budget in (("team", 49152), ("parallel", 49152), ("serial", 202752)):
        a = Spec.load(aops / f"{mode}.yaml")
        b = Spec.load(small / f"{mode}.yaml")
        assert a.loop.prompt == b.loop.prompt
        assert a.loop.while_.agent_output_tokens == b.loop.while_.agent_output_tokens == budget
        for spec in (a, b):
            assert spec.compute.kind == "local"
            assert (spec.inference.temperature, spec.inference.top_p, spec.inference.top_k,
                    spec.inference.reasoning_effort) == (1.0, 1.0, 40, "off")
        first = yaml.safe_load((aops / f"sweep-{mode}.yaml").read_text())
        second = yaml.safe_load((small / f"sweep-{mode}.yaml").read_text())
        first["matrix"] = second["matrix"]
        assert first["overrides"].pop("task") == {"secrets": ["JUDGE_API_KEY"]}
        assert first == second
    full = yaml.safe_load((aops / "aops-math-tasks.yaml").read_text())
    assert len(full) == 400
    assert len({entry["task"]["selector"] for entry in full.values()}) == 400
    assert all(set(entry) == {"task"} and set(entry["task"]) == {"selector"}
               for entry in full.values())


@pytest.mark.parametrize("benchmark,mode,mem,cpus", [
    (benchmark, mode, mem, cpus)
    for benchmark in ("aops-math", "smallmath")
    for mode, mem, cpus in (("serial", "6G", 4), ("parallel", "12G", 7), ("team", "12G", 7))
] + [("programbench", "serial", "16G", 9), ("programbench", "team", "32G", 17)])
def test_sweep_worker_resources(benchmark, mode, mem, cpus):
    sweep = yaml.safe_load((ROOT / benchmark / f"sweep-{mode}.yaml").read_text())
    compute = sweep["overrides"]["compute"]
    assert (compute["mem"], compute["cpus"]) == (mem, cpus)
    assert cpus * 2000 >= int(mem.removesuffix("G")) * 1024


@pytest.mark.parametrize("benchmark", ["aops-math", "smallmath"])
@pytest.mark.parametrize("mode", ["team", "parallel", "serial"])
def test_math_cli_model_overrides(benchmark, mode, monkeypatch):
    monkeypatch.setenv("BUCKET_ID", "example/evals")
    path = ROOT / benchmark
    flags = ["--model", "Example/Checkpoint", "--inference.revision", "sft-step-96"]
    spec = load_with_flags(path / f"{mode}.yaml", {}, *flags)
    assert spec.model == "Example/Checkpoint" and spec.inference.revision == "sft-step-96"
    result = CliRunner().invoke(app, ["sweep", str(path / f"sweep-{mode}.yaml"), "--plan", *flags])
    assert result.exit_code == 0, result.output
    cells = json.loads(result.stdout)
    assert len(cells) == (400 if benchmark == "aops-math" else 600)
    assert all(cell["model"] == "Example/Checkpoint" and
               cell["inference"]["revision"] == "sft-step-96" for cell in cells)
    plan = make_plan(path / f"sweep-{mode}.yaml", overrides={"model": "Example/Checkpoint",
                     "inference": {"revision": "sft-step-96"}})
    assert all(cell.spec.model == "Example/Checkpoint" and
               cell.spec.inference.revision == "sft-step-96" for cell in plan.cells)


def test_math_sampling_overrides_hub_generation_config():
    spec = Spec.load(ROOT / "aops-math/team.yaml")
    swarm = compile_spec(spec, {"repo": "example", "selector": "example", "revision": spec.task.revision})
    resolved = swarm.types["agent"].resolved_model
    requests = []

    def hub(request):
        requests.append(request)
        return httpx.Response(200, json={"temperature": 0.2, "top_p": 0.7, "top_k": 5})

    with httpx.Client(transport=httpx.MockTransport(hub)) as client:
        pin_sampling(resolved, "pi", client, None, {})
    assert requests
    assert resolved.sampling_params() == {"temperature": 1.0, "top_p": 1.0, "top_k": 40}
    assert resolved.inference.reasoning_effort == "off"
    model, inference, _ = for_run(swarm)
    assert model == spec.model
    assert (inference.temperature, inference.top_p, inference.top_k, inference.reasoning_effort) == (1.0, 1.0, 40, "off")


@pytest.mark.parametrize("mode", ["team", "parallel", "serial"])
def test_full_aops_sweep(mode, monkeypatch):
    monkeypatch.setenv("BUCKET_ID", "example/evals")
    plan = make_plan(ROOT / "aops-math" / f"sweep-{mode}.yaml")
    assert len(plan.cells) == 400
    assert all(cell.spec.task.secrets == ["JUDGE_API_KEY"] for cell in plan.cells)

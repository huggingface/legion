import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.trial.hooks import TrialEvent

from legion.harbor.harnesses.pi import (
    HF_CHAT_EXTENSION,
    PI_CONFIG_DIR,
    attach_pi_setup,
    build_output_budget_extension,
    pi_output_capped,
    terminal_pi_error,
)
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
    js = build_output_budget_extension(1000)
    assert "const budget = 1000;" in js and "ctx?.abort?.()" in js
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


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_output_budget_extension_enforces_compaction_hooks_with_node(tmp_path):
    """Extension hooks clamp ctx.model.maxTokens for single and split-turn compactions, cancel
    compaction when budget is exhausted, and abort once compaction usage reaches the cap."""
    ext = tmp_path / "ext.mjs"
    ext.write_text(build_output_budget_extension(500))
    driver = tmp_path / "driver.mjs"
    driver.write_text(
        f"""
import init from {json.dumps(str(ext))};
const handlers = {{}};
init({{ on(name, fn) {{ handlers[name] = fn; }} }});
let aborts = 0;
const model = {{ maxTokens: 500 }};
const ctx = {{ model, abort() {{ aborts++; }} }};

// Turn 1 spends 300 -> 200 left; split-turn compaction has 2 calls -> perCall=100.
handlers.message_end({{ message: {{ role: "assistant", usage: {{ output: 300 }} }} }}, ctx);
const resSplit = handlers.session_before_compact({{
  preparation: {{ isSplitTurn: true, messagesToSummarize: [1], turnPrefixMessages: [1] }},
}}, ctx);
if (resSplit?.cancel || model.maxTokens !== 100) {{
  throw new Error(`expected split compaction clamp=100, got cancel=${{resSplit?.cancel}} maxTokens=${{model.maxTokens}}`);
}}

// Compaction spends 200 -> total 500 >= budget -> aborts and cancels any further compaction.
handlers.session_compact({{ compactionEntry: {{ usage: {{ output: 200 }} }} }}, ctx);
if (aborts !== 1) throw new Error(`expected abort after session_compact, got ${{aborts}}`);
const resExhausted = handlers.session_before_compact({{ preparation: {{ isSplitTurn: false }} }}, ctx);
if (!resExhausted?.cancel || aborts !== 2) {{
  throw new Error(`expected cancelled compaction when exhausted, got ${{JSON.stringify(resExhausted)}} aborts=${{aborts}}`);
}}
console.log("OK");
"""
    )
    proc = subprocess.run(["node", str(driver)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip() == "OK"


@pytest.mark.skipif(not shutil.which("pi"), reason="needs pinned pi CLI")
def test_output_budget_extension_caps_auto_compaction_against_pi_sdk(tmp_path):
    """Against the real Pi SDK with a local fake OpenAI backend, automatic context compaction
    (threshold and overflow) respects the remaining output budget and never pushes total output
    tokens past the hard cap."""
    def run_pi_scenario(*, budget: int, scenario: str):
        reqs: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reqs.append(body)
                n = len(reqs)
                cap = body.get("max_completion_tokens") or body.get("max_tokens")
                if scenario == "overflow" and n == 1:
                    chunks = [
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                             {"index": 0, "id": "call_1", "type": "function",
                              "function": {"name": "bash", "arguments": "{\"command\":\"printf 'a%.0s' {1..400}\"}"}}
                         ]}, "finish_reason": None}]},
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                         "usage": {"prompt_tokens": 2000, "completion_tokens": 300, "total_tokens": 2300}},
                    ]
                elif scenario == "overflow" and n == 2:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": {
                        "message": "This model's maximum context length is 10000 tokens. However, you requested 10500 tokens."
                    }}).encode())
                    return
                elif n == 1:
                    first_out = 400 if scenario == "threshold_room" else 500
                    chunks = [
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "working on it " * 20}, "finish_reason": None}]},
                        {"id": "c1", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 8500, "completion_tokens": first_out, "total_tokens": 8500 + first_out}},
                    ]
                else:
                    out_toks = min(cap or 9999, 9999)
                    chunks = [
                        {"id": f"c{n}", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "summary"}, "finish_reason": None}]},
                        {"id": f"c{n}", "object": "chat.completion.chunk", "model": "test-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 200, "completion_tokens": out_toks, "total_tokens": 200 + out_toks}},
                    ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            d = tmp_path / scenario
            (d / "extensions").mkdir(parents=True)
            (d / "extensions" / "legion-output-budget.js").write_text(build_output_budget_extension(budget))
            (d / "settings.json").write_text(json.dumps({
                "compaction": {"enabled": True, "reserveTokens": 2000, "keepRecentTokens": 50}
            }))
            (d / "models.json").write_text(json.dumps({
                "providers": {
                    "custom": {
                        "baseUrl": f"http://127.0.0.1:{port}/v1",
                        "api": "openai-completions",
                        "apiKey": "FAKE_KEY",
                        "models": [{
                            "id": "test-model", "name": "test-model", "reasoning": False,
                            "input": ["text"],
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                            "contextWindow": 10000, "maxTokens": budget,
                        }],
                    }
                }
            }))
            env = {**os.environ, "PI_CODING_AGENT_DIR": str(d), "FAKE_KEY": "sk-test"}
            proc = subprocess.run(
                ["pi", "--print", "--mode", "json", "--provider", "custom", "--model", "test-model",
                 "--session-dir", str(d / "sessions"), "solve " + ("x " * 200)],
                env=env, capture_output=True, text=True, timeout=30, check=False,
            )
            assert proc.returncode == 0, proc.stderr
            out = d / "pi.txt"
            out.write_text(proc.stdout)
            return reqs, out
        finally:
            srv.shutdown()

    # 1. Threshold auto-compaction with 100 tokens remaining: compaction request clamped to 100.
    reqs, out = run_pi_scenario(budget=500, scenario="threshold_room")
    assert len(reqs) == 2
    assert reqs[0]["max_completion_tokens"] == 500
    assert reqs[1]["max_completion_tokens"] == 100
    assert terminal_pi_error(out, max_output_tokens=500) is None

    # 2. Threshold auto-compaction when budget already exhausted (500/500): compaction cancelled.
    reqs_exhausted, _ = run_pi_scenario(budget=500, scenario="threshold_exhausted")
    assert len(reqs_exhausted) == 1

    # 3. Overflow auto-compaction (willRetry=True): clamped to remaining 200, then retry aborted.
    reqs_overflow, out_overflow = run_pi_scenario(budget=500, scenario="overflow")
    assert len(reqs_overflow) == 3
    assert reqs_overflow[2]["max_completion_tokens"] == 200
    assert terminal_pi_error(out_overflow, max_output_tokens=500) is None
    assert pi_output_capped(out_overflow, max_output_tokens=500) is True

"""Optional native Pi regression: LEGION_PI_CLI points to its installed CLI JS."""

import json
import os
import shlex
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from legion.harbor.harnesses.pi import HF_CHAT_EXTENSION
from legion.worker.adapters.harbor import make_adapter

from .test_adapter import endpoint_spec, install, pi_models, read, start


@pytest.fixture
def completion_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": "test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def adapter_fakes(monkeypatch):
    return install(monkeypatch.setattr)


def run_pi(tmp_path, provider, flags, extension=False):
    assert urlsplit(provider["baseUrl"]).hostname == "127.0.0.1"
    config = tmp_path / "config"
    config.mkdir()
    (config / "models.json").write_text(json.dumps({"providers": {"harbor-endpoint": provider}}))
    if extension:
        extensions = config / "extensions"
        extensions.mkdir()
        (extensions / "legion-hf.js").write_text(HF_CHAT_EXTENSION)
    # With the sanitized environment, Node would otherwise fall back to the account's home.
    preload = tmp_path / "isolate-home.cjs"
    preload.write_text(
        'require("node:os").homedir = () => __dirname;\n'
        'require("node:module").syncBuiltinESMExports();\n'
    )
    result = subprocess.run(
        [
            "node", "--require", str(preload), os.environ["LEGION_PI_CLI"], "--print", "--mode", "json",
            "--no-session", "--no-tools", "--provider", "harbor-endpoint",
            "--model", provider["models"][0]["id"], *flags, "Reply OK.",
        ],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "PI_CODING_AGENT_DIR": str(config),
            "PI_OFFLINE": "1",
            "OPENAI_API_KEY": "fake-key",
        },
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    messages = [event["message"] for event in events if event["type"] == "message_end"]
    assert messages[-1]["content"] == [{"type": "text", "text": "OK"}], messages[-1].get("errorMessage")


@pytest.mark.skipif(not os.environ.get("LEGION_PI_CLI"), reason="native Pi not configured")
@pytest.mark.parametrize("extension, expected_role", [(False, "developer"), (True, "system")])
def test_native_pi_reasoning_request(tmp_path, completion_server, extension, expected_role):
    base_url, requests = completion_server
    run_pi(tmp_path, {
        "baseUrl": base_url,
        "apiKey": "fake-key",
        "api": "openai-completions",
        "models": [{"id": "test-model", "reasoning": True}],
    }, ["--thinking", "low"], extension)
    [(path, payload)] = requests
    assert path == "/v1/chat/completions"
    assert payload["messages"][0]["role"] == expected_role
    assert payload["messages"][-1] == {
        "role": "user",
        "content": [{"type": "text", "text": "Reply OK."}],
    }
    assert payload["reasoning_effort"] == "low"


@pytest.mark.skipif(not os.environ.get("LEGION_PI_CLI"), reason="native Pi not configured")
@pytest.mark.parametrize("setting, expected_template, expected_effort", [
    ({}, None, None),
    ({"reasoning_effort": "off"}, None, None),
    ({"reasoning_effort": "low"}, None, "low"),
    ({"api_format": "vllm_chat_completions"}, None, None),
    ({"api_format": "vllm_chat_completions", "reasoning_effort": None}, None, None),
    ({"api_format": "vllm_chat_completions", "reasoning_effort": "off"}, {"enable_thinking": False}, None),
    ({"api_format": "vllm_chat_completions", "reasoning_effort": "on"}, {"enable_thinking": True}, None),
    ({"api_format": "vllm_chat_completions", "reasoning_effort": "low"},
     {"enable_thinking": True, "reasoning_effort": "low"}, None),
])
async def test_native_pi_reasoning_modes(
    tmp_path, adapter_fakes, completion_server, setting, expected_template, expected_effort,
):
    base_url, requests = completion_server
    ts = endpoint_spec({"urls": [base_url], **setting})
    adapter = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    try:
        _, events = await start(adapter)
        await adapter.send("go")
        await read(events, "turn_ended")
        provider = pi_models(adapter_fakes)
        command = shlex.split(adapter_fakes.pi[0])
        flags = command[command.index("--thinking"):][:2] if "--thinking" in command else []
    finally:
        await adapter.close()

    # The actual Pi release sends the request with the worker's config and thinking flag.
    run_pi(tmp_path, provider, flags)
    [(path, payload)] = requests
    assert path == "/v1/chat/completions"
    for name, expected in (("chat_template_kwargs", expected_template), ("reasoning_effort", expected_effort)):
        if expected is None:
            assert name not in payload
        else:
            assert payload[name] == expected
    if expected_template is not None:
        assert payload["messages"][0]["role"] == "system"


@pytest.mark.skipif(not os.environ.get("LEGION_PI_CLI"), reason="native Pi not configured")
async def test_native_pi_preserves_hosted_reasoning_mapping(tmp_path, adapter_fakes, completion_server):
    base_url, requests = completion_server
    ts = endpoint_spec({"urls": ["https://openrouter.ai/api/v1"], "reasoning_effort": "low"})
    adapter = make_adapter(tmp_path / "work" / "agent-0000", "agent-0000", ts)
    try:
        _, events = await start(adapter)
        await adapter.send("go")
        await read(events, "turn_ended")
        provider = pi_models(adapter_fakes)
        assert provider["baseUrl"] == "https://openrouter.ai/api/v1"
        command = shlex.split(adapter_fakes.pi[0])
        flags = command[command.index("--thinking"):][:2]
    finally:
        await adapter.close()

    # Pi 1.5.0 detects OpenRouter by a substring of the base URL. Keep the request on loopback.
    run_pi(tmp_path, {**provider, "baseUrl": f"{base_url}/openrouter.ai"}, flags)
    [(path, payload)] = requests
    assert path == "/v1/openrouter.ai/chat/completions"
    assert payload["reasoning"] == {"effort": "low"}
    assert "chat_template_kwargs" not in payload and "reasoning_effort" not in payload

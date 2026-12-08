"""A fake model server's `GET /v1/models` (and the HF router's), and the Hub's
generation_config.json files, for the controller's inference check
(legion.controller.inference): every test's apply and every tiny run's controller use it
(conftest.py, tests/harbor/fake_worker.py), so no test reaches a real server."""

from __future__ import annotations

import json
from urllib.parse import unquote, urlsplit

import httpx
from huggingface_hub import constants

HUB_HOST = urlsplit(constants.ENDPOINT).hostname

# The models the fake serves, on every URL and through every router provider below
MODELS = ("m", "m2", "lead", "fake-model", "Qwen/Qwen3.8-27B", "Qwen/Small", "moonshotai/Kimi-K2.5",
          "deepseek-ai/DeepSeek-V4.1-Flash-1017")
PROVIDERS = ("fake", "cerebras", "deepinfra", "novita")
WINDOW = 32768


def listing(models=MODELS, window: int | None = WINDOW, providers=PROVIDERS) -> dict:
    """One reply that reads both ways: a server's (`max_model_len`) and the router's
    (`providers` with `context_length` and tool support)."""
    extra = {"max_model_len": window} if window else {}
    ctx = {"context_length": window} if window else {}
    return {"object": "list", "data": [
        {"id": m, "object": "model", **extra,
         "providers": [{"provider": p, "status": "live", "supports_tools": True, **ctx}
                       for p in providers]}
        for m in models]}


def generation_config(request: httpx.Request, configs: dict | None) -> httpx.Response | None:
    """The Hub's answer to a generation_config.json request: `configs["<model>@<revision>"]`,
    else at main `configs[model]`, else 404; None for any other request."""
    path = request.url.raw_path.decode().split("?")[0]
    if request.url.host != HUB_HOST or not path.endswith("/generation_config.json"):
        return None
    model, _, revision = path.removeprefix("/").removesuffix("/generation_config.json").rpartition(
        "/resolve/")
    revision = unquote(revision)
    found = (configs or {}).get(f"{model}@{revision}")
    if found is None and revision == "main":
        found = (configs or {}).get(model)
    return (httpx.Response(200, text=json.dumps(found))  # Python's JSON: `Infinity` as files have it
            if found is not None
            else httpx.Response(404, text="Entry not found"))


def transport(reply: dict | None = None, seen: list | None = None,
              generation: dict | None = None) -> httpx.MockTransport:
    """`GET .../models` answers `reply` (default: `listing()`), the Hub's generation_config.json
    `generation[model]` (default: none, 404); `seen` collects the URLs asked."""
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        if (hub := generation_config(request, generation)) is not None:
            return hub
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json=reply or listing())
        return httpx.Response(404, json={"error": "not faked"})
    return httpx.MockTransport(handle)

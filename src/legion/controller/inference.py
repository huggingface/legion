"""The inference check (docs/open-models.md "Model check and context window"): each type's
model is served where its `inference` block says, and the context window it is served with is
pinned into the spec (`resolved_model.context_window`), for Pi's model config and `legion status`.

The controller runs it at apply (`check`) and preflight runs it before its probe
(`context_window`), with `GET <url>/models` on each endpoint as written:
- the HF router lists each model with its providers (`context_length`, `supports_tools`): the
  model must be listed, and a named provider must serve it with tools. A request reaches that
  provider, or under a policy (no provider, or `fastest`, `cheapest`, `preferred`) any provider
  with tools;
- a server you run lists the names it serves, and `model` must be one of them; vLLM and SGLang
  report `max_model_len`. The Messages API resolves aliases via `<url>/v1/models/<model>`.

A block with `preflight: false` is not checked: its window is `inference.context_window`, or
Pi's default without one.
The window is the smallest over the servers or providers a request may reach, each one's own,
or `inference.context_window` for one that reports none; without either, the apply is refused.
A block's `max_tokens` must fit that window (minus OUTPUT_MARGIN_TOKENS for the input).

The same check pins each type's sampling (docs/open-models.md "Sampling"): the block's own
`temperature`, `top_p` and `top_k`, and for an open-weights model on Pi's Chat Completions the
fields it leaves unset from the model's Hub `generation_config.json` (`do_sample: false` is
greedy: temperature 0), read at the block's `revision` (main when unset). A missing, gated or
unreachable file leaves them unset.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from huggingface_hub import constants, get_token

from legion.models import (
    HF_ROUTER_URL,
    HUB_REPO_RE,
    HFRouter,
    Inference,
    ResolvedModel,
    SwarmSpec,
    max_tokens_error,
)
from legion.redact import MIN_SECRET, REDACTED, scrub

log = logging.getLogger(__name__)

TIMEOUT_S = 15.0
# The `check` transport when its caller passes none (None: the network). Tests and their tiny
# runs put a fake model server here (tests/fake_models.py).
TRANSPORT: httpx.BaseTransport | None = None


class InferenceError(Exception):
    pass


def _entries(listing: Any) -> list[dict]:
    data = listing.get("data") if isinstance(listing, dict) else None
    return [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []


def _window(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def context_window(inference: Inference, model: str, listings: Mapping[str, Any],
                   block: str = "inference") -> int:
    """The context window `model` is served with on `inference` (its block named `block`), from
    each endpoint's `GET /models` reply (`listings`, by URL): the smallest over the servers or
    router providers a request may reach, `inference.context_window` for one that reports none.
    Raises InferenceError, naming what is served when the model is not, the server or
    provider that reports no window when there is no fallback, or a `max_tokens` the
    window cannot hold."""
    windows = []
    for where, window in served_windows(inference, model, listings):
        window = window or inference.context_window
        if window is None:
            raise InferenceError(f"{where} reports no context window for {model!r}: set "
                                 f"{block}.context_window")
        windows.append(window)
    # the block's own context_window was checked by the spec; the served one may be smaller
    if error := max_tokens_error(inference.max_tokens, min(windows)):
        raise InferenceError(f"{block}.{error}")
    return min(windows)


def served_windows(inference: Inference, model: str,
                   listings: Mapping[str, Any]) -> list[tuple[str, int | None]]:
    """(where, window or None) of each server, or each router provider a request may reach,
    that serves `model`. Raises InferenceError, naming what is served, when the model is not."""
    if inference.hf_router is not None:
        return _router_windows(inference.hf_router, model, listings[HF_ROUTER_URL])
    out = []
    for url in inference.endpoints:
        entries = _entries(listings[url])
        entry = next((e for e in entries if e.get("id") == model), None)
        if entry is None:
            served = ", ".join(sorted(str(e.get("id")) for e in entries)) or "nothing"
            raise InferenceError(f"{url} does not serve {model!r}; it serves: {served}")
        out.append((url, _window(entry.get("max_model_len"))))
    return out


def _router_windows(router: HFRouter, model: str, listing: Any) -> list[tuple[str, int | None]]:
    entries = _entries(listing)
    entry = next((e for e in entries if e.get("id") == model), None)
    if entry is None:
        near = [e["id"] for e in entries if str(e.get("id", "")).lower() == model.lower()]
        raise InferenceError(f"the HF router does not list {model!r}"
                             + (f" (did you mean {near[0]!r}?)" if near else "")
                             + f": see {HF_ROUTER_URL}/models")
    providers = [p for p in entry.get("providers") or [] if isinstance(p, dict)]
    tools = [p for p in providers if p.get("supports_tools") is True]
    if not router.policy:
        named = next((p for p in providers if p.get("provider") == router.provider), None)
        if named is None or named.get("supports_tools") is not True:
            listed = ", ".join(sorted(str(p.get("provider")) for p in tools)) or "none"
            what = "does not serve" if named is None else "does not list tool support for"
            raise InferenceError(f"HF router provider {router.provider!r} {what} {model!r}; "
                                 f"providers with tool support: {listed}")
        tools = [named]
    elif not tools:
        raise InferenceError(f"no HF router provider lists tool support for {model!r}")
    return [(f"HF router provider {p.get('provider')!r}", _window(p.get("context_length")))
            for p in tools]


# Hosted APIs of proprietary models: their defaults are the provider's, never the Hub's
_PROPRIETARY_HOSTS = frozenset({"api.openai.com", "api.anthropic.com"})


def hub_defaults_apply(inference: Inference, model: str, harness: str | None) -> bool:
    """Whether `model`'s Hub generation_config.json gives the block's sampling defaults: Pi on
    an OpenAI Chat Completions block the controller may call, serving a Hub-shaped `org/name`
    that no proprietary API hosts."""
    return (harness in (None, "pi") and inference.preflight
            and inference.api_format in ("openai_chat_completions", "vllm_chat_completions")
            and HUB_REPO_RE.fullmatch(model) is not None
            and not any((urlsplit(u).hostname or "").rstrip(".") in _PROPRIETARY_HOSTS
                        for u in inference.urls or []))


def _finite(value: Any) -> float | None:
    """A JSON number as a finite float, else None (a bool, Infinity, NaN, or an integer too
    large for a float)."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:  # a JSON integer literal such as 10**400
        return None
    return number if math.isfinite(number) else None


def generation_defaults(config: Any) -> dict[str, float | int]:
    """The sampling a generation_config.json sets: `do_sample: false` is greedy (temperature
    0, no top_p or top_k); otherwise its temperature, top_p and top_k where valid and finite
    (a top_k of 0 or less turns top-k off, so it sets none)."""
    if not isinstance(config, dict):
        return {}
    if config.get("do_sample") is False:
        return {"temperature": 0.0}
    out: dict[str, float | int] = {}
    t, p, k = _finite(config.get("temperature")), _finite(config.get("top_p")), config.get("top_k")
    if t is not None and t >= 0:
        out["temperature"] = t
    if p is not None and 0 < p <= 1:
        out["top_p"] = p
    if isinstance(k, int) and not isinstance(k, bool) and k >= 1:
        out["top_k"] = k
    return out


def fetch_generation_config(client: httpx.Client, model: str, token: str | None,
                            revision: str | None = None) -> Any:
    """`model`'s generation_config.json on the Hub at `revision` (None: main), or None when the
    repo, revision or file is missing, gated, or the Hub cannot be reached."""
    rev = quote(revision or "main", safe="")
    url = f"{constants.ENDPOINT.rstrip('/')}/{model}/resolve/{rev}/generation_config.json"
    try:
        r = client.get(url, headers={"Authorization": f"Bearer {token}"} if token else {},
                       timeout=TIMEOUT_S, follow_redirects=True)
    except httpx.HTTPError as e:
        log.info("generation_config.json of %s: %s: %s", model, type(e).__name__, e)
        return None
    if r.status_code != 200:
        log.info("generation_config.json of %s: HTTP %s", model, r.status_code)
        return None
    try:
        return r.json()
    except ValueError:
        return None


def pin_sampling(r: ResolvedModel, harness: str | None, client: httpx.Client,
                 token: str | None, configs: dict[str, Any]) -> None:
    """Fill the sampling fields `r` leaves unset from its model's Hub generation_config.json
    at the block's `revision` when that applies (hub_defaults_apply); `configs` caches the
    files by model and revision."""
    if not hub_defaults_apply(r.inference, r.model_id, harness):
        return
    at = f"{r.model_id}@{r.inference.revision or 'main'}"
    if at not in configs:
        configs[at] = fetch_generation_config(client, r.model_id, token, r.inference.revision)
    for field, value in generation_defaults(configs[at]).items():
        if getattr(r, field) is None:
            setattr(r, field, value)


ANTHROPIC_VERSION = "2023-06-01"


def api_root(inference: Inference, url: str) -> str:
    """Where the API's paths start on endpoint `url`: Anthropic's are under `/v1` and Gemini's
    under `/v1beta`, which their URLs leave out (as the harnesses take them); the OpenAI APIs'
    URLs end in it."""
    if inference.api_format == "google_generate_content":
        return f"{url}/v1beta"
    return f"{url}/v1" if inference.api_format == "anthropic_messages" else url


def auth_headers(inference: Inference, key: str | None) -> dict[str, str]:
    """The key as the block's API takes it: `x-api-key` (and the version header) for
    Anthropic Messages, else `Authorization: Bearer`."""
    if inference.api_format == "anthropic_messages":
        return {"anthropic-version": ANTHROPIC_VERSION, **({"x-api-key": key} if key else {})}
    if inference.api_format == "google_generate_content":
        return {"x-goog-api-key": key} if key else {}
    return {"Authorization": f"Bearer {key}"} if key else {}


# Formats whose model list is looked up per model (`{root}/models/{model}`), not listed.
PER_MODEL_LOOKUP = ("anthropic_messages", "google_generate_content")


def _models_endpoint(inference: Inference, url: str, model: str) -> str:
    base = f"{api_root(inference, url)}/models"
    return f"{base}/{quote(model, safe='')}" if inference.api_format in PER_MODEL_LOOKUP else base


def endpoint_label(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}{parts.path}"


def provider_error(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def provider_http_detail(response: httpx.Response, key: str | None) -> str:
    """Render a permanent HTTP error without exposing provider credentials or raw bodies."""
    status = f"HTTP {response.status_code}"
    if not 400 <= response.status_code < 500:
        return status
    msg = provider_error(response).get("message")
    if not isinstance(msg, str):
        return status
    if key and len(key) < MIN_SECRET:
        msg = msg.replace(key, REDACTED)
    msg = scrub(msg.encode(), [key] if key else []).decode()
    return f"{status}: {' '.join(msg.split())[:200]}"


def _get(client: httpx.Client, inference: Inference, url: str,
         key: str | None, model: str) -> Any:
    models = _models_endpoint(inference, url, model)
    try:
        r = client.get(models, headers=auth_headers(inference, key), timeout=TIMEOUT_S)
    except httpx.HTTPError as e:
        raise InferenceError(f"GET {endpoint_label(models)}: {type(e).__name__}") from None
    if r.status_code >= 400:
        raise InferenceError(f"GET {endpoint_label(models)}: {provider_http_detail(r, key)}")
    return _model_reply(inference, endpoint_label(models), model, r)


async def aget(client: httpx.AsyncClient, inference: Inference, url: str,
               key: str | None, model: str) -> Any:
    """Fetch model metadata for preflight."""
    models = _models_endpoint(inference, url, model)
    r = await client.get(models, headers=auth_headers(inference, key), timeout=TIMEOUT_S)
    r.raise_for_status()
    return _model_reply(inference, endpoint_label(models), model, r)


def _model_reply(inference: Inference, endpoint: str, requested: str,
                 response: httpx.Response) -> Any:
    reply = _reply(endpoint, response)
    if inference.api_format == "google_generate_content":
        # Gemini answers {"name": "models/<id>", "inputTokenLimit": ...} for one model.
        if not isinstance(reply, dict) or not str(reply.get("name") or "").startswith("models/"):
            raise InferenceError(f"GET {endpoint}: missing model name")
        return {"data": [{"id": requested, "max_model_len": reply.get("inputTokenLimit")}]}
    if inference.api_format != "anthropic_messages":
        return reply
    if not isinstance(reply, dict) or not isinstance(reply.get("id"), str) or not reply["id"]:
        raise InferenceError(f"GET {endpoint}: missing model id")
    # A successful per-model lookup may resolve an alias to a different canonical id.
    return {"data": [{**reply, "id": requested}]}


def _reply(models: str, r: httpx.Response) -> Any:
    try:
        return r.json()
    except ValueError:
        raise InferenceError(f"GET {models}: not JSON") from None


def check(spec: SwarmSpec, secrets: Mapping[str, str],
          transport: httpx.BaseTransport | None = None,
          previous: SwarmSpec | None = None) -> None:
    """Pin each type's context window into `spec`, or raise InferenceError naming the type. A
    type whose block (but `max_working`, the controller's) and model are those of `previous`
    (the applied spec) keeps its window without a call: a re-apply does not need the servers
    up, and the window stays the one its workers' Trials hold. Sampling is pinned likewise
    (pin_sampling), and kept from `previous` with the window."""
    listings: dict[tuple[str, str, str | None, str | None], Any] = {}
    configs: dict[str, Any] = {}  # generation_config.json by model@revision
    hub_token = secrets.get("HF_TOKEN") or get_token()
    with httpx.Client(transport=transport or TRANSPORT) as client:
        for name, ts in spec.types.items():
            r = ts.resolved_model
            where = f"types.{name}.model {r.model_id!r} on {r.provider_name}"
            key = (secrets.get(r.inference.key_env) or None) if r.inference.key_env else None
            harness = ts.harbor.config.get("harness") if ts.harbor else None
            if key is None and harness not in (None, "pi"):  # also with preflight: false
                # Codex and Claude Code call their provider's API: no keyless or logged-in default
                raise InferenceError(f"{where}: {harness} needs the secret "
                                     f"{r.inference.key_env}, which is not set on the controller")
            if harness not in (None, "pi") and r.inference.max_tokens is not None:
                # compile refuses it too; a swarm spec put to the API directly comes here
                raise InferenceError(f"{where}: {r.provider_name}.max_tokens is Pi's "
                                     f"maxTokens; harness {harness} does not take it")
            old = previous.types[name].resolved_model if previous and name in previous.types else None
            if (old is not None and old.context_window and (old.inference.held(), old.model_id)
                    == (r.inference.held(), r.model_id)):
                r.context_window = old.context_window
                for field, value in old.sampling_params().items():
                    if getattr(r, field) is None:
                        setattr(r, field, value)
                continue
            pin_sampling(r, harness, client, hub_token, configs)
            if not r.inference.preflight:  # endpoints the controller cannot reach
                r.context_window = r.inference.context_window
                continue
            try:
                got = {}
                for url in r.inference.endpoints:
                    model = r.model_id if r.inference.api_format in PER_MODEL_LOOKUP else None
                    at = (url, r.inference.api_format, key, model)
                    if at not in listings:
                        listings[at] = _get(client, r.inference, url, key, r.model_id)
                    got[url] = listings[at]
                r.context_window = context_window(r.inference, r.model_id, got, r.provider_name)
            except InferenceError as e:
                hint = (f" ({r.inference.key_env} is not set on the controller)"
                        if r.inference.key_env and key is None and "HTTP 401" in str(e) else "")
                raise InferenceError(f"{where}: {e}{hint}") from None

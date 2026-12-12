"""Preflight: one small tool-calling request per model and inference block in a spec.

Run by the controller, which holds the inference keys (the same secrets it hands to jobs, read
by the names in `api_key_env`). Each probe first checks that the endpoints serve the model (the
inference check's `GET /models`, controller/inference.py), then runs two turns, the way a
harness starts: turn one asks the model to call a trivial tool; turn two sends the model's
output back with the tool's result and must complete. A server that accepts turn one but fails
the follow-up (some HF router providers do) fails preflight. Zero reported usage is a warning.
Models are probed, non-streamed, on the API Pi speaks to them (`inference.api_format`): Chat
Completions, Responses or Anthropic Messages. A tool call the model writes as text is no tool
call: Pi takes only the API's structured calls. A block with `preflight: false` is not probed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import httpx

from legion.controller.inference import (
    InferenceError,
    aget,
    api_root,
    auth_headers,
    context_window,
    endpoint_label,
    provider_error,
    provider_http_detail,
)
from legion.hub_retry import jittered_delay
from legion.models import (
    ApiFormat,
    PreflightFailure,
    PreflightReport,
    PreflightResult,
    ResolvedModel,
    SwarmSpec,
    wire_api_format,
)
from legion.redact import scrub

DEFAULT_TIMEOUT_S = 60.0
PROBE_BUDGET_S = 120.0
PROBE_ATTEMPTS = 3
MAX_OUTPUT_TOKENS = 1024
PROMPT = (
    "This is a connectivity check. Call the get_time tool with timezone set to UTC. "
    "Do not answer in text."
)
TOOL_DESCRIPTION = "Return the current time in a timezone."
TOOL_RESULT = "2026-01-01T12:00:00Z"
TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"timezone": {"type": "string", "description": "IANA timezone, e.g. UTC"}},
    "required": ["timezone"],
}


def chat_request(r: ResolvedModel) -> dict[str, Any]:
    """Turn one: non-streamed, temperature 0."""
    body = {
        "model": r.request_model,
        "messages": [{"role": "user", "content": PROMPT}],
        "tools": [{"type": "function", "function": {"name": "get_time", "description": TOOL_DESCRIPTION,
                                                    "parameters": TOOL_SCHEMA}}],
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    if (kwargs := r.inference.thinking_template_kwargs()) is not None:
        body["chat_template_kwargs"] = kwargs
    return body


class ProbeError(Exception):
    pass


class ProviderOverload(ProbeError):
    """A provider explicitly reported overload in an otherwise successful HTTP response."""


class NoToolCall(ProbeError):
    """A server answered turn one without a tool call."""


async def _post(client, url, body, headers, timeout) -> dict[str, Any]:
    """One non-streamed call -> its JSON object."""
    resp = await client.post(url, json=body, headers=headers, timeout=timeout)
    resp.raise_for_status()
    try:
        data = resp.json()
    except ValueError as e:
        raise ProbeError("not JSON") from e
    if not isinstance(data, dict):
        raise ProbeError("not a JSON object")
    error = data.get("error")
    if isinstance(error, dict) and any(
        error.get(name) in ("overloaded_error", "server_overloaded", "rate_limit_exceeded")
        for name in ("type", "code")
    ):
        raise ProviderOverload("provider reported overload")
    return data


def _tokens(usage: Any, *names: str) -> int:
    u = usage if isinstance(usage, dict) else {}
    return sum(int(u.get(n) or 0) for n in names)


async def _chat_turn(client, url, body, headers, timeout) -> tuple[dict[str, Any], int]:
    """One non-streamed Chat Completions call -> (assistant message, tokens reported)."""
    data = await _post(client, url, body, headers, timeout)
    choices = data.get("choices")
    if not choices:
        raise ProbeError("no choices in the reply")
    tokens = _tokens(data.get("usage"), "prompt_tokens", "completion_tokens")
    return choices[0].get("message") or {}, tokens


_THINK = re.compile(r"^\s*(?:<think>)?(.*?)</think>\s*", re.DOTALL)


def visible(content: Any) -> Any:
    """A reply without its inline reasoning (`<think>...</think>answer`, or `...</think>answer`
    when the chat template opened the tag): what goes back in the follow-up turn."""
    if not isinstance(content, str):
        return content
    if m := _THINK.match(content):
        return content[m.end():]
    return "" if content.lstrip().startswith("<think>") else content


async def _probe_chat_at(client, base: str, r: ResolvedModel, key: str | None,
                         result: PreflightResult, timeout: float) -> int:
    url = f"{base}/chat/completions"
    headers = {**r.headers, **auth_headers(r.inference, key)}
    body = chat_request(r)
    msg, tok1 = await _chat_turn(client, url, body, headers, timeout)
    calls = [c for c in msg.get("tool_calls") or [] if isinstance(c, dict)]
    result.tool_call_seen = bool(calls)
    if not calls:
        raise NoToolCall("the reply has no tool call; agents on this model cannot use tools")
    sent = {"role": "assistant", "content": visible(msg.get("content")), "tool_calls": calls}
    body2 = {**body, "messages": [*body["messages"], sent, *(
        {"role": "tool", "tool_call_id": c.get("id"), "content": TOOL_RESULT} for c in calls)]}
    _, tok2 = await _chat_turn(client, url, body2, headers, timeout)
    return tok1 + tok2


def responses_request(r: ResolvedModel) -> dict[str, Any]:
    """Turn one on the Responses API: non-streamed and not stored, as Pi calls it. No
    temperature: reasoning models refuse one."""
    return {
        "model": r.request_model,
        "input": [{"role": "user", "content": PROMPT}],
        "tools": [{"type": "function", "name": "get_time", "description": TOOL_DESCRIPTION,
                   "parameters": TOOL_SCHEMA}],
        "tool_choice": "auto",
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }


def _response_output(data: dict[str, Any]) -> list[dict[str, Any]]:
    if data.get("status") != "completed" or data.get("error") or data.get("incomplete_details"):
        status = data.get("status")
        if status in ("failed", "incomplete"):
            raise ProbeError(f"response did not complete ({status})")
        raise ProbeError("response did not complete")
    output = data.get("output")
    if not isinstance(output, list) or not all(isinstance(item, dict) for item in output):
        raise ProbeError("no output in the reply")
    return output


async def _probe_responses_at(client, base: str, r: ResolvedModel, key: str | None,
                              result: PreflightResult, timeout: float) -> int:
    url = f"{base}/responses"
    headers = {**r.headers, **auth_headers(r.inference, key)}
    body = responses_request(r)
    data = await _post(client, url, body, headers, timeout)
    output = _response_output(data)
    calls = [c for c in output if c.get("type") == "function_call"]
    result.tool_call_seen = bool(calls)
    if not calls:
        raise NoToolCall("the reply has no function call; agents on this model cannot use tools")
    # Stateless replay keeps the ordered response items, including encrypted reasoning and ids.
    body2 = {**body, "input": [*body["input"], *output, *(
        {"type": "function_call_output", "call_id": c.get("call_id"), "output": TOOL_RESULT}
        for c in calls)]}
    data2 = await _post(client, url, body2, headers, timeout)
    _response_output(data2)
    return sum(_tokens(d.get("usage"), "input_tokens", "output_tokens") for d in (data, data2))


def messages_request(r: ResolvedModel) -> dict[str, Any]:
    """Turn one on Anthropic's Messages API: non-streamed."""
    return {
        "model": r.request_model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "messages": [{"role": "user", "content": PROMPT}],
        "tools": [{"name": "get_time", "description": TOOL_DESCRIPTION,
                   "input_schema": TOOL_SCHEMA}],
        "tool_choice": {"type": "auto"},
    }


async def _probe_messages_at(client, base: str, r: ResolvedModel, key: str | None,
                             result: PreflightResult, timeout: float) -> int:
    url = f"{api_root(r.inference, base)}/messages"
    headers = {**r.headers, **auth_headers(r.inference, key)}
    body = messages_request(r)
    data = await _post(client, url, body, headers, timeout)
    content = data.get("content")
    if not isinstance(content, list):
        raise ProbeError("no content in the reply")
    calls = [c for c in content if isinstance(c, dict) and c.get("type") == "tool_use"]
    result.tool_call_seen = bool(calls)
    if not calls:
        raise NoToolCall("the reply has no tool_use block; agents on this model cannot use "
                         "tools")
    body2 = {**body, "messages": [*body["messages"], {"role": "assistant", "content": content},
                                  {"role": "user", "content": [
                                      {"type": "tool_result", "tool_use_id": c.get("id"),
                                       "content": TOOL_RESULT} for c in calls]}]}
    data2 = await _post(client, url, body2, headers, timeout)
    if not isinstance(data2.get("content"), list):
        raise ProbeError("no content in the reply")
    return sum(_tokens(d.get("usage"), "input_tokens", "output_tokens") for d in (data, data2))


def generate_content_request(r: ResolvedModel) -> dict[str, Any]:
    """Turn one on Gemini's generateContent API: non-streamed (the model is in the URL)."""
    return {
        "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
        "tools": [{"functionDeclarations": [{"name": "get_time", "description": TOOL_DESCRIPTION,
                                             "parameters": TOOL_SCHEMA}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"maxOutputTokens": MAX_OUTPUT_TOKENS},
    }


def _candidate_parts(data: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = data.get("candidates")
    content = candidates[0].get("content") if isinstance(candidates, list) and candidates and \
        isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        raise ProbeError("no content in the reply")
    return [p for p in parts if isinstance(p, dict)]


async def _probe_generate_content_at(client, base: str, r: ResolvedModel, key: str | None,
                                     result: PreflightResult, timeout: float) -> int:
    url = f"{api_root(r.inference, base)}/models/{quote(r.request_model, safe='')}:generateContent"
    headers = {**r.headers, **auth_headers(r.inference, key)}
    body = generate_content_request(r)
    data = await _post(client, url, body, headers, timeout)
    parts = _candidate_parts(data)
    calls = [p for p in parts if isinstance(p.get("functionCall"), dict)]
    result.tool_call_seen = bool(calls)
    if not calls:
        raise NoToolCall("the reply has no functionCall part; agents on this model cannot use "
                         "tools")
    # The model's parts go back as they came (thought signatures included), then the results.
    body2 = {**body, "contents": [*body["contents"], {"role": "model", "parts": parts},
                                  {"role": "user", "parts": [
                                      {"functionResponse": {"name": c["functionCall"].get("name"),
                                                            "response": {"result": TOOL_RESULT}}}
                                      for c in calls]}]}
    data2 = await _post(client, url, body2, headers, timeout)
    # The answer to a tool result may be empty: a candidate that finished is enough.
    candidates = data2.get("candidates")
    first = candidates[0] if isinstance(candidates, list) and candidates else None
    if not isinstance(first, dict) or first.get("finishReason") not in ("STOP", "MAX_TOKENS"):
        raise ProbeError("the reply did not finish")
    return sum(_tokens(d.get("usageMetadata"), "promptTokenCount", "candidatesTokenCount",
                       "thoughtsTokenCount") for d in (data, data2))


# `inference.api_format` -> (the API's name in the report, one server's two turns)
APIS: dict[ApiFormat, str] = {
    "openai_chat_completions": "chat_completions",
    "openai_responses": "responses",
    "anthropic_messages": "messages",
    "google_generate_content": "generate_content",
}
PROBES = {
    "openai_chat_completions": _probe_chat_at,
    "openai_responses": _probe_responses_at,
    "anthropic_messages": _probe_messages_at,
    "google_generate_content": _probe_generate_content_at,
}


def hint(r: ResolvedModel) -> str:
    """The likely cause of a failed tool call, for the error."""
    if r.inference.hf_router is not None:
        return (f" (try another provider in {r.provider_name}.hf_router.provider: "
                "some fail tool calls)")
    return (" (check the server's tool-calling flags, e.g. vLLM's --enable-auto-tool-choice "
            "--tool-call-parser for the model family)")


async def probe(
    client: httpx.AsyncClient, r: ResolvedModel, key: str | None, types: list[str],
) -> PreflightResult:
    """The model check, then turn one asks for a tool call and turn two sends the call back
    with its result, the way a harness does on its first tool use (on the block's API, not
    streamed). `key` None with a key named: not probed (unverified)."""
    p = r.inference
    result = PreflightResult(model=r.qualified, provider=r.provider_name, types=types,
                             api=APIS[wire_api_format(p.api_format)], ok=False)
    if not p.preflight:
        result.unverified = True
        result.warning = "unverified: inference.preflight is disabled for this block"
        return result
    if p.key_env and not key:
        result.unverified = True
        result.warning = (f"unverified: secret {p.key_env} is not set on the controller, "
                          "so the model was not probed")
        return result
    if not p.endpoints and p.hf_jobs and p.urls is None:
        result.unverified = True
        result.warning = "unverified: managed inference will be probed after server startup"
        return result
    if not p.endpoints:
        result.failures = [PreflightFailure.configuration]
        result.error = "no inference endpoints are available to probe"
        return result

    t0 = time.monotonic()
    outcomes = await asyncio.gather(*(_probe_endpoint(client, r, key, base, result)
                                      for base in p.endpoints))
    result.latency_ms = int((time.monotonic() - t0) * 1000)
    failed = [(base, outcome) for base, outcome in zip(p.endpoints, outcomes, strict=True)
              if not outcome.ok]
    if failed:
        result.tool_call_seen = all(outcome.tool_call_seen for _, outcome in failed)
        result.failures = list(dict.fromkeys(kind for _, outcome in failed for kind in outcome.failures))
        errors = [outcome.error if len(p.endpoints) == 1 else f"{endpoint_label(base)}: {outcome.error}"
                  for base, outcome in failed]
        result.error = " | ".join(errors)[:800]
        return result
    result.tool_call_seen = True
    result.follow_up_ok = result.ok = True
    result.usage_reported = any(outcome.usage_reported for outcome in outcomes)
    if not result.usage_reported:
        result.warning = "; ".join(filter(None, [result.warning, (
            "the server reported zero token usage on streamed requests; "
            "legion cannot count this model's cost")]))
    return result


def _failure(exc: Exception, key: str | None) -> tuple[PreflightFailure, str]:
    kind = PreflightFailure
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            error = provider_error(exc.response)
            if any(error.get(field) in ("insufficient_quota", "billing_hard_limit_reached")
                   for field in ("code", "type")):
                return kind.configuration, "HTTP 429: provider quota exhausted"
        if status in (429, 529):
            return kind.overloaded, f"HTTP {status}"
        if status == 408:
            return kind.timeout, f"HTTP {status}"
        if 500 <= status < 600 and status not in (501, 505, 511):
            return kind.server_error, f"HTTP {status}"
        if status in (401, 403):
            return kind.authentication, provider_http_detail(exc.response, key)
        return kind.configuration, provider_http_detail(exc.response, key)
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return kind.timeout, "request timed out"
    if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError)):
        return kind.connection, f"connection failed ({type(exc).__name__})"
    if isinstance(exc, ProviderOverload):
        return kind.overloaded, str(exc)
    if isinstance(exc, InferenceError):
        return kind.configuration, str(exc)
    if isinstance(exc, ProbeError):
        return kind.tool_calling, str(exc)
    return kind.configuration, f"invalid provider request or reply ({type(exc).__name__})"


async def _probe_endpoint(client, r, key, base, result):
    """Retry this endpoint only, with one deadline for metadata, both turns and sleeps."""
    deadline = time.monotonic() + PROBE_BUDGET_S
    p = r.inference if not r.inference.urls else r.inference.model_copy(update={"urls": [base]})
    # Validate the context window on every endpoint, including the smallest one in a pool.
    for attempt in range(PROBE_ATTEMPTS):
        outcome = result.model_copy()
        metadata = True
        try:
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                listing = await aget(client, p, base, key, r.model_id)
                context_window(p, r.model_id, {base: listing}, r.provider_name)
                metadata = False
                call = PROBES[wire_api_format(p.api_format)]
                tokens = await call(client, base, r, key, outcome, DEFAULT_TIMEOUT_S)
        except (InferenceError, ProbeError, httpx.HTTPError, TimeoutError, ValueError, KeyError,
                TypeError, AttributeError) as exc:
            kind, detail = _failure(exc, key)
            detail = detail.replace(base, endpoint_label(base))
            detail = scrub(detail.encode(), [key] if key else []).decode()[:400]
            if metadata:
                error = detail if isinstance(exc, InferenceError) else f"model metadata: {detail}"
            elif isinstance(exc, NoToolCall):
                error = detail + hint(r)
            else:
                turn = "follow-up turn (tool result sent back)" if outcome.tool_call_seen else "first turn"
                error = f"{turn}: {detail}" + ("" if kind.transient else hint(r))
            outcome.error, outcome.failures = error, [kind]
            if not kind.transient or attempt + 1 == PROBE_ATTEMPTS:
                return outcome
            delay = jittered_delay(exc, attempt, base=2.0)
            if time.monotonic() + delay >= deadline:
                return outcome
            await asyncio.sleep(delay)
        else:
            outcome.ok = True
            outcome.usage_reported = tokens > 0
            return outcome


def probe_key(r: ResolvedModel, key: str | None) -> str:
    """Fingerprint what the probe sends and validates, including the authentication identity."""
    settings = r.inference.held().model_dump(mode="json")
    return hashlib.sha256(json.dumps(
        [settings, r.model_id, r.request_model, r.reasoning, r.headers, key], sort_keys=True
    ).encode()).hexdigest()


def models_to_probe(spec: SwarmSpec) -> list[tuple[ResolvedModel, list[str]]]:
    """Distinct (inference block, model id, reasoning, API) in the spec, with their types."""
    seen: dict[tuple, tuple[ResolvedModel, list[str]]] = {}
    for type_name, ts in spec.types.items():
        r = ts.resolved_model
        if r is None:
            continue
        key = (r.provider_name, probe_key(r, None))
        seen.setdefault(key, (r, []))[1].append(type_name)
    return list(seen.values())


async def run_preflight(
    spec: SwarmSpec, secrets: Mapping[str, str], client: httpx.AsyncClient, *, resolve=None
) -> PreflightReport:
    results = await asyncio.gather(*(
        (resolve or probe)(client, r, secrets.get(r.inference.key_env) if r.inference.key_env else None,
                           types)
        for r, types in models_to_probe(spec)
    ))
    return PreflightReport(swarm=spec.swarm, ok=all(x.ok or x.unverified for x in results),
                           unverified=sum(x.unverified for x in results), results=list(results))

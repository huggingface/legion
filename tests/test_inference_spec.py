"""`inference:` in a swarm spec: the block, resolution and pinning (docs/open-models.md)."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from pydantic import ValidationError

from legion.harbor.spec import Spec
from legion.models import HF_ROUTER_URL, Inference, SwarmSpec, TypeSpec

from .conftest import HB

URLS = {"urls": ["http://vllm-a.example:8000/v1", "http://vllm-b.example:8000/v1"], "max_working": 3}
VLLM = {**URLS, "api_format": "vllm_chat_completions"}


def spec(types: dict, inference: dict | None = None, **extra) -> SwarmSpec:
    return SwarmSpec.model_validate({
        "swarm": "s", "namespace": "ns", "bucket_id": "ns/b",
        **({"inference": inference} if inference is not None else {}), "types": types, **extra})


def err(types: dict, inference: dict | None = None, **extra) -> str:
    with pytest.raises(ValidationError) as e:
        spec(types, inference, **extra)
    return str(e.value)


def test_the_hf_router_is_the_default():
    r = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B"}}).types["a"].resolved_model
    assert r.inference.hf_router is not None and r.inference.endpoints == [HF_ROUTER_URL]
    assert r.request_model == r.model_id == "Qwen/Qwen3.8-27B"
    assert r.inference.key_env == "HF_TOKEN" and r.provider_name == "inference"
    assert r.pricing == [0, 0, 0]


@pytest.mark.parametrize("block, key", [
    ({"urls": ["http://gpu-01:8000/v1"]}, None),
    ({"hf_router": {}}, "HF_TOKEN"),
    ({"hf_jobs": {"flavor": "a100-large", "tool_call_parser": "hermes"}}, "HF_TOKEN")])
def test_an_empty_api_key_env_is_unset(block, key):
    """`api_key_env: ${KEY_ENV:-}` left empty: the block's own default key, as if unset."""
    inference = Inference(**block, api_key_env="")
    assert inference.api_key_env is None and inference.key_env == key
    assert inference == Inference(**block)


@pytest.mark.parametrize("block, error", [
    ({"max_tokens": 0}, "greater than or equal to 1"),
    ({"max_tokens": True}, "valid integer"),  # strict: YAML `true` is no 1
    ({"max_tokens": 1, "context_window": 4096},
     "the 4096-token context window leaves no room for output after 4096 tokens for the input"),
    ({"max_tokens": 81920, "context_window": 81920},
     "max_tokens 81920 does not fit the 81920-token context window: keep it at most 77824"),
])
def test_max_tokens_must_leave_room_for_the_input(block, error):
    with pytest.raises(ValidationError, match=error):
        Inference(**block)
    assert Inference(max_tokens=77824, context_window=81920).max_tokens == 77824


@pytest.mark.parametrize("block, error", [
    ({"temperature": -0.1}, "greater than or equal to 0"),
    ({"temperature": True}, "must be a number, not a boolean"),
    ({"temperature": "inf"}, "finite number"),  # a spec's `.inf` would be stored as null
    ({"temperature": float("nan")}, "finite number"),
    ({"top_p": float("nan")}, "finite number"),
    ({"top_p": 0}, "greater than 0"),
    ({"top_p": 1.5}, "less than or equal to 1"),
    ({"top_k": 0}, "greater than or equal to 1"),
    ({"top_k": True}, "valid integer"),  # strict: YAML `true` is no 1
    ({"top_k": 2.5}, "valid integer"),
    # Pi sends samplingParams on the OpenAI APIs only: refused rather than dropped
    ({"urls": ["https://api.anthropic.com"], "api_format": "anthropic_messages", "temperature": 0.5},
     "temperature: Pi sends sampling settings on OpenAI Chat Completions and Responses only"),
    ({"urls": ["https://g.example"], "api_format": "google_generate_content", "top_p": 0.9},
     "not google_generate_content"),
    ({"urls": ["https://api.openai.com/v1"], "api_format": "openai_responses", "top_k": 20},
     "top_k: the OpenAI API does not take it"),
    ({"urls": ["https://api.openai.com/v1"], "top_k": 20}, "top_k: the OpenAI API does not take it"),
])
def test_sampling_is_refused_where_a_request_cannot_carry_it(block, error):
    with pytest.raises(ValidationError, match=error):
        Inference(**block)


@pytest.mark.parametrize("block, error", [
    ({"urls": ["http://gpu:8000/v1"], "revision": "-x"}, "a Hub branch, tag or commit"),
    ({"urls": ["http://gpu:8000/v1"], "revision": "a..b"}, "a Hub branch, tag or commit"),
    ({"urls": ["http://gpu:8000/v1"], "revision": "v1 --trust-remote-code"}, "a Hub branch"),
    ({"urls": ["http://gpu:8000/v1"], "revision": "refs/pr/"}, "a Hub branch, tag or commit"),
    ({"hf_router": {}, "revision": "main"}, "the HF router's providers serve their own copy"),
    ({"urls": ["https://router.huggingface.co/v1"], "revision": "main"}, "a hosted API"),
    ({"urls": ["https://api.openai.com/v1"], "revision": "main"}, "a hosted API"),
    ({"hf_jobs": {"flavor": "l4x1", "tool_call_parser": "hermes", "vllm_args": ["revision=v2"]}},
     "set inference.revision instead"),
])
def test_a_revision_is_a_safe_hub_ref_on_servers_that_can_pin_it(block, error):
    with pytest.raises(ValidationError, match=error):
        Inference(**block)


def test_a_revision_is_pinned_with_a_hub_model():
    jobs = {"hf_jobs": {"flavor": "l4x1", "tool_call_parser": "hermes"}}
    assert Inference(**jobs, revision="").revision is None  # `${MODEL_REVISION:-}` left unset
    for revision in ("main", "v1.0", "refs/pr/1", "a" * 40):
        assert Inference(urls=["http://gpu:8000/v1"], revision=revision).revision == revision
    s = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B"}}, {**jobs, "revision": "v1.0"})
    assert s.types["a"].resolved_model.inference.revision == "v1.0"
    assert "'my-model' is not a Hub model id" in err(
        {"a": {**HB, "model": "my-model"}}, {"urls": ["http://gpu:8000/v1"], "revision": "v1"})


def test_sampling_fields_are_optional_and_pinned_with_the_model():
    """Unset by default (`${TEMPERATURE:-}` too); what a block sets is its resolved_model's."""
    assert Inference(temperature="", top_p="").sampling_params() == {}
    assert Inference(urls=["https://api.openai.com/v1"], api_format="openai_responses",
                     temperature=1.0, top_p=0.5).sampling_params() == {"temperature": 1.0, "top_p": 0.5}
    s = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B"},
              "b": {**HB, "model": "Qwen/Small", "inference": {"urls": ["http://gpu:8000/v1"]}}},
             {"temperature": 0.6, "top_k": 20})
    assert s.types["a"].resolved_model.sampling_params() == {"temperature": 0.6, "top_k": 20}
    assert s.types["b"].resolved_model.sampling_params() == {}  # its own block replaces the run's
    with pytest.raises(ValidationError, match="harness codex does not take sampling settings"):
        spec({"a": {**HB, "model": "gpt-5", "harbor": {**HB["harbor"], "config": {
            **HB["harbor"]["config"], "harness": "codex"}}}},
             {"urls": ["https://api.openai.com/v1"], "api_key_env": "K", "temperature": 1.0})


@pytest.mark.parametrize("block, error", [
    ({"hf_router": {}}, "hf_router requires api_format: openai_chat_completions"),
    ({"urls": ["https://api.openai.com/v1"]}, "requires a vLLM-compatible endpoint"),
    ({"urls": ["https://API.OPENAI.COM./v1"]}, "requires a vLLM-compatible endpoint"),
    ({"urls": ["https://openrouter.ai/api/v1"]}, "requires a vLLM-compatible endpoint"),
])
def test_vllm_format_rejects_conflicting_hosted_endpoints(block, error):
    with pytest.raises(ValidationError, match=error):
        Inference(**block, api_format="vllm_chat_completions")


@pytest.mark.parametrize("block", [URLS, {"hf_router": {}}, {
    **URLS, "api_format": "openai_responses",
}])
def test_reasoning_on_is_specific_to_vllm_chat(block):
    with pytest.raises(ValidationError, match="reasoning_effort: on requires vLLM Chat Completions"):
        Inference(**block, reasoning_effort="on")


@pytest.mark.parametrize("effort,expected", [
    (None, None), ("", None),
    ("off", {"enable_thinking": False}),
    ("on", {"enable_thinking": True}),
    ("low", {"enable_thinking": True, "reasoning_effort": "low"}),
])
def test_vllm_reasoning_effort_round_trip(effort, expected):
    inference = Inference(**VLLM, reasoning_effort=effort)
    restored = Inference.model_validate_json(inference.model_dump_json())
    assert restored.api_format == "vllm_chat_completions"
    assert restored.reasoning_effort == (effort or None)
    assert restored.thinking_template_kwargs() == expected


@pytest.mark.parametrize("effort", ["medium", "xhigh"])
def test_explicit_qwen38_fp8_thinking_accepts_supported_effort(effort):
    settings = {"enable_thinking": True, "reasoning_effort": effort}
    s = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B-FP8"}}, {**VLLM, "reasoning_effort": effort})
    assert s.types["a"].resolved_model.inference.thinking_template_kwargs() == settings


@pytest.mark.parametrize("effort", ["minimal", "high", "max"])
def test_explicit_qwen38_fp8_thinking_rejects_unsupported_effort(effort):
    with pytest.raises(ValidationError, match=f"reasoning_effort {effort!r} is unsupported"):
        spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B-FP8"}},
             {**VLLM, "reasoning_effort": effort})


def test_managed_server_reasoning_uses_vllm_after_url_pinning():
    s = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B"}}, {
        "hf_jobs": {"flavor": "a100-large", "tool_call_parser": "qwen3_coder"},
        "reasoning_effort": "low",
    })
    r = s.types["a"].resolved_model
    r.inference = r.inference.model_copy(update={"urls": URLS["urls"]})
    stored = SwarmSpec.model_validate(s.model_dump(mode="json")).types["a"].resolved_model
    assert stored.inference.urls == URLS["urls"]
    assert stored.inference.thinking_template_kwargs() == {
        "enable_thinking": True, "reasoning_effort": "low",
    }


def test_vllm_chat_checks_the_swarm_type_harness():
    worker = {**HB, "model": "example-model", "harbor": {**HB["harbor"], "config": {
        **HB["harbor"]["config"], "harness": "codex",
    }}}
    with pytest.raises(ValidationError, match="vLLM Chat Completions requires the Pi harness"):
        spec({"worker": worker}, VLLM)


@pytest.mark.parametrize("namespace", [" ", "my org", "org\n", "org\r\nX-HF-Bill-To: other",
                                       "org/other", "ümlaut", "_org"])
def test_both_spec_forms_reject_malformed_namespace(namespace):
    with pytest.raises(ValidationError, match="namespace must be"):
        spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B"}}, namespace=namespace)
    with pytest.raises(ValidationError, match="namespace must be"):
        Spec.model_validate({"name": "demo", "namespace": namespace, "model": "Qwen/Qwen3.8-27B",
                             "task": {"repo": "ns/tasks",
                                      "selector": "task"}})


@pytest.mark.parametrize("namespace", ["", "my-org", "HuggingFaceSwarms", "org.test_1"])
def test_valid_namespace_names_preserve_explicit_router_billing(namespace):
    s = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B"}}, namespace=namespace)
    assert s.namespace == namespace
    assert s.types["a"].resolved_model.headers == ({"X-HF-Bill-To": namespace} if namespace else {})


@pytest.mark.parametrize(("provider", "sent", "policy"), [
    ("deepinfra", "Qwen/Qwen3.8-27B:deepinfra", False), ("cheapest", "Qwen/Qwen3.8-27B:cheapest", True)])
def test_a_router_provider_or_policy_is_added_to_the_model(provider, sent, policy):
    s = spec({"a": {**HB, "model": "Qwen/Qwen3.8-27B", "pricing": [1, 2, 0.5]}},
             {"hf_router": {"provider": provider}}, namespace="huggingface")
    r = s.types["a"].resolved_model
    assert r.request_model == sent and r.inference.hf_router.policy is policy
    assert r.model_id == "Qwen/Qwen3.8-27B" and r.pricing == [1, 2, 0.5]  # priced as the Hub id
    assert r.headers == {"X-HF-Bill-To": "huggingface"}


@pytest.mark.parametrize("model", ["huggingface/Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B:deepinfra"])
def test_the_router_takes_a_plain_hub_id(model):
    msg = err({"a": {**HB, "model": model}})
    assert "types.a.model" in msg and "inference.hf_router.provider" in msg


def test_servers_you_run_take_any_name_and_no_key():
    r = spec({"a": {**HB, "model": "qwen3.5:2b"}}, URLS).types["a"].resolved_model
    assert r.request_model == "qwen3.5:2b" and r.inference.key_env is None
    assert r.inference.endpoints == URLS["urls"] and r.headers == {}


def test_agents_spread_over_several_urls():
    one = Inference(urls=["http://a:8000/v1", "http://b:8000/v1", "http://c:8000/v1"])
    agents = [f"agent-{i:03d}" for i in range(60)]
    picked = {a: one.endpoint_for("s", a) for a in agents}
    assert set(picked.values()) == set(one.urls)  # every server gets agents
    assert all(one.endpoint_for("s", a) == u for a, u in picked.items())  # stable
    fewer = Inference(urls=one.urls[:2])  # a server removed: only its agents move
    assert all(fewer.endpoint_for("s", a) == u for a, u in picked.items() if u in fewer.urls)


def test_concurrent_runs_spread_their_same_named_agents():
    """A sweep: 40 `consecutive-id` teams of 4 on 14 shared servers. Every team's agent-001
    used to land on one server (40 agents there, 80 on another, 11 servers idle)."""
    servers = Inference(urls=[f"http://gpu-{i:02d}:8000/v1" for i in range(14)])
    runs = [f"s3-maze-{t:02d}" for t in range(40)]
    load = Counter(servers.endpoint_for(r, f"agent-{n:03d}") for r in runs for n in range(1, 5))
    assert len(load) == 14 and max(load.values()) <= 2 * 160 / 14  # a share is 11.4
    assert len({servers.endpoint_for(r, "agent-001") for r in runs}) >= 10


@pytest.mark.parametrize(("inference", "needle"), [
    ({"urls": ["http://a/v1"], "hf_router": {}}, "set one of hf_router, urls or hf_jobs, not hf_router and urls"),
    ({"urls": ["ftp://a/v1"]}, "HTTP(S) URL without credentials"),
    ({"urls": ["http://user:pw@a/v1"]}, "HTTP(S) URL without credentials"),
    ({"urls": ["http://a/v1", "http://a/v1/"]}, "must not repeat a URL"),
    ({"urls": []}, "at least one URL"),
    ({"metrics": True}, "it needs urls"),
    ({"urls": ["http://a/v1"], "metrics": True, "preflight": False}, "preflight: false keeps"),
    ({"api_format": "gemini_chat"}, "google_generate_content"),
    ({"api_key_env": "hf_abc-123"}, "env var name"),
    ({"max_working": 0}, "greater than or equal to 1"),
    ({"hf_router": {"provider": "deepinfra:fast"}}, "must be a name"),
    ({"base_url": "http://a/v1"}, "Extra inputs are not permitted"),
])
def test_block_validation(inference, needle):
    assert needle in err({"a": {**HB, "model": "m"}}, inference)


@pytest.mark.parametrize("api_format", ["openai_responses", "anthropic_messages"])
@pytest.mark.parametrize("router", [{}, {"hf_router": {"provider": "deepinfra"}}])
def test_the_router_only_accepts_chat_completions(api_format, router):
    inference = {**router, "api_format": api_format}
    msg = err({"a": {**HB, "model": "Qwen/Qwen3.8-27B"}}, inference)
    assert "hf_router requires api_format: openai_chat_completions" in msg


def test_a_type_runs_on_its_own_block():
    s = spec({"a": {**HB, "model": "m"}, "b": {**HB, "model": "m", "inference": URLS}},
             {"hf_router": {"provider": "deepinfra"}})
    assert s.types["a"].provider_name == "inference"
    assert s.types["b"].provider_name == "types.b.inference"
    assert s.inference_blocks()["types.b.inference"].max_working == 3


@pytest.mark.parametrize(("compute", "backend", "url", "needle"), [
    ("hf-jobs", "hf-sandbox", "http://localhost:8000/v1", "cannot reach"),
    ("local", "hf-sandbox", "http://10.53.0.7:8000/v1", "cannot reach"),
    ("local", "e2b", "http://10.53.0.7:8000/v1", "cannot reach"),
    ("slurm", "podman", "http://127.0.0.1:8000/v1", "each worker's own node"),
])
def test_agents_must_reach_the_servers(compute, backend, url, needle):
    t = {**HB, "model": "m", "harbor": {**HB["harbor"], "config": {
        "task": {}, "environment": {"backend": backend}}}}
    msg = err({"a": t}, {"urls": [url]}, compute={"kind": compute})
    assert "inference.urls" in msg and needle in msg
    if compute == "slurm":  # a cluster address is fine there
        spec({"a": t}, {"urls": ["http://10.53.0.7:8000/v1"]}, compute={"kind": compute})


def test_the_pinned_context_window_stays_while_block_and_model_do():
    s = spec({"a": {**HB, "model": "m"}}, URLS)
    s.types["a"].resolved_model.context_window = 32768  # as the controller's apply pins it
    stored = SwarmSpec.model_validate_json(s.model_dump_json())
    assert stored.types["a"].resolved_model.context_window == 32768
    moved = json.loads(s.model_dump_json())
    moved["inference"]["urls"] = ["http://vllm-c.example:8000/v1"]
    assert SwarmSpec.model_validate(moved).types["a"].resolved_model.context_window is None


def test_hand_written_resolved_model_is_replaced():
    raw = {**HB, "model": "Qwen/Qwen3.8-27B", "pricing": [0.3, 1.2, 0.3],
           "resolved_model": {"provider_name": "x", "inference": URLS, "model_id": "evil",
                              "pricing": [0, 0, 0]}}
    r = spec({"w": raw}).types["w"].resolved_model
    assert (r.model_id, r.pricing, r.provider_name) == ("Qwen/Qwen3.8-27B", [0.3, 1.2, 0.3],
                                                        "inference")


def test_standalone_typespec_is_unresolved():
    ts = TypeSpec(**HB, model="Qwen/Qwen3.8-27B")
    assert ts.resolved_model is None and ts.harness_model == "Qwen/Qwen3.8-27B"


def test_a_stored_swarm_that_does_not_load_is_skipped(tmp_path, caplog):
    from legion.controller.store import Store

    store = Store(tmp_path)
    good = spec({"w": {**HB, "model": "m"}}, URLS)
    store.put_swarm(good, 0)
    parsed = store.get_swarm(good.swarm)["spec"]  # parsed once per stored JSON
    assert store.get_swarm(good.swarm)["spec"] is parsed is store.list_swarms()[0]["spec"]
    # a swarm stored before `inference:` (its `providers:` dropped, its model prefixed) does not load
    old = good.model_dump(mode="json") | {"swarm": "old", "providers": {"inference": {
        "type": "openai_compat", "base_url": HF_ROUTER_URL, "api_key_env": "HF_TOKEN"}}}
    old.pop("inference")
    old["types"]["w"]["model"] = "inference:huggingface/Qwen/Qwen3.8-27B:deepinfra"
    store._x("INSERT INTO swarms (name, spec, applied_at) VALUES (?, ?, 0)",
             ["old", json.dumps(old)])
    with caplog.at_level("ERROR", logger="legion.controller.store"):
        assert [r["name"] for r in store.list_swarms()] == [good.swarm]
        assert [r["name"] for r in store.list_swarms()] == [good.swarm]  # logged once
    assert len(caplog.records) == 1 and "swarm old: stored spec" in caplog.text
    with pytest.raises(ValidationError):
        store.get_swarm("old")
    store.close()

"""Compatibility setup for native Pi against Hugging Face's chat API."""

import json
import shlex
from pathlib import Path

from harbor.trial.hooks import TrialEvent

# Harbor 0.25 writes models.json after AGENT_START and does not expose Pi's
# supportsDeveloperRole setting. Use Pi's native extension hook instead.
PI_CONFIG_DIR = "/tmp/harbor-pi-agent"
OUTPUT_BUDGET_EXTENSION_PATH = f"{PI_CONFIG_DIR}/extensions/legion-output-budget.js"
HF_CHAT_EXTENSION = """export default function (pi) {
  pi.on("before_provider_request", (event) => {
    const payload = event.payload;
    if (!Array.isArray(payload?.messages)) return;
    return {
      ...payload,
      messages: payload.messages.map((message) =>
        message.role === "developer" ? { ...message, role: "system" } : message
      ),
    };
  });
}
"""


def build_output_budget_extension(budget: int) -> str:
    """Pi extension that enforces a remaining per-agent output token budget within one turn:
    clamps each model call's max output tokens to the remaining room and aborts the turn once
    cumulative output tokens reach `budget`."""
    return f"""export default function (pi) {{
  const budget = {int(budget)};
  let spent = 0;

  const addUsage = (usage) => {{
    const out = Number(usage?.output ?? 0);
    if (Number.isFinite(out) && out > 0) spent += out;
  }};

  pi.on("before_provider_request", (event) => {{
    const payload = event.payload;
    if (!payload || typeof payload !== "object") return;
    const left = Math.max(1, budget - spent);
    const next = {{ ...payload }};
    if (typeof next.max_tokens === "number") next.max_tokens = Math.min(next.max_tokens, left);
    if (typeof next.max_completion_tokens === "number") {{
      next.max_completion_tokens = Math.min(next.max_completion_tokens, left);
    }}
    if (typeof next.max_output_tokens === "number") {{
      next.max_output_tokens = Math.min(next.max_output_tokens, left);
    }}
    return next;
  }});

  pi.on("message_end", (event) => {{
    const message = event?.message;
    if (!message || (message.role !== "assistant" && message.role !== "toolResult")) return;
    addUsage(message.usage);
  }});

  pi.on("compaction_end", (event) => {{
    addUsage(event?.result?.usage);
  }});

  pi.on("turn_end", (_event, ctx) => {{
    if (spent >= budget) ctx.abort();
  }});
}}
"""


def attach_pi_setup(trial, inference):
    """`inference`: the agent's block (legion.models.Inference)."""
    if inference.hf_router is None or inference.reasoning_effort in (None, "off"):
        return

    prepared = False

    async def prepare_pi(event):
        nonlocal prepared
        if prepared:
            return
        directory = f"{PI_CONFIG_DIR}/extensions"
        await trial.agent.exec_as_agent(
            trial.agent_environment,
            f"mkdir -p {directory} && printf %s {shlex.quote(HF_CHAT_EXTENSION)} "
            f"> {directory}/legion-hf.js",
            timeout_sec=30,
        )
        prepared = True

    trial.add_hook(TrialEvent.AGENT_START, prepare_pi)


def terminal_pi_error(
    path: Path, max_turns: int | None = None, max_output_tokens: int | None = None
) -> str | None:
    """Read native Pi events without treating recovered errors or expected budget aborts
    (Harbor's max_turns or Legion's output-budget extension) as failures."""
    if not path.is_file():
        return None
    last = None
    completed_turns = 0
    turns_before_last = 0
    output_tokens = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "turn_end":
                completed_turns += 1
            elif kind == "compaction_end":
                usage = (event.get("result") or {}).get("usage") or {}
                output_tokens += int(usage.get("output") or 0)
            if kind != "message_end":
                continue
            message = event.get("message")
            if isinstance(message, dict):
                if message.get("role") in ("assistant", "toolResult"):
                    usage = message.get("usage") or {}
                    output_tokens += int(usage.get("output") or 0)
                if message.get("role") == "assistant":
                    last = message
                    turns_before_last = completed_turns
    # Harbor's turn-budget extension and Legion's output-budget extension both abort the next
    # request via ctx.abort() after the budget is exhausted.
    if (
        last
        and last.get("errorMessage") == "This operation was aborted"
        and not last.get("content")
        and (
            (max_turns is not None and turns_before_last >= max_turns)
            or (max_output_tokens is not None and output_tokens >= max_output_tokens)
        )
    ):
        return None
    if last and (last.get("errorMessage") or last.get("stopReason") == "error"):
        return str(last.get("errorMessage") or "Pi ended with a provider error")
    return None


def pi_output_capped(path: Path, max_output_tokens: int | None) -> bool:
    """The Pi turn aborted cleanly at Legion's per-turn output token budget."""
    return (
        max_output_tokens is not None
        and terminal_pi_error(path, max_output_tokens=max_output_tokens) is None
        and terminal_pi_error(path) == "This operation was aborted"
    )

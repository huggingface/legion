"""Derived latency of a run (docs/export.md "Derived latency"): the agents' raw harness sessions
replayed under the five rules of Avalon-M1, Appendix C.2 (https://www.gr.inc/avalonm1.pdf),
so serving load (queueing, batching) does not change a run's latency.

1. Each agent has its own clock. A model call adds n_in / prefill_rate + n_out / decode_rate:
   n_out is its output (reasoning included), n_in the prompt tokens new to the context (its
   prompt minus the last call's prompt; the whole prompt after a compaction, a new session or a
   context that shrank). A compaction call is charged in full.
2. A tool call adds its measured execution time; a step's tools add the union of their intervals.
3. Waiting is free: idle time between turns and `message_board.wait` calls add nothing.
4. A spawned agent starts at its parent's clock at the spawn. An agent shown a board message (in
   a tool result, or named by a loop prompt's notices) moves its clock to the sender's clock at
   the message's `created_at`, if that is later.
5. The run's latency is the largest clock; the agent that holds it is the critical one.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from legion.controller.loop import NOTICE_HEAD
from legion.redact import safe_file

PREFILL_RATE = 15_000.0  # tokens/s, the paper's constants
DECODE_RATE = 50.0
WAIT = "message_board.wait"  # a blocked wait for board messages: free (rule 3)
GLOBS = {"pi": "*.jsonl", "codex": "**/rollout-*.jsonl", "claude-code": "projects/**/*.jsonl"}
# a board message as msgboard serializes it (also JSON-escaped inside a tool's output)
MESSAGE = re.compile(r'\\*"id\\*":\s*(\d+),\s*\\*"channel_id\\*":\s*\d+,\s*\\*"seq\\*"')
COMPACT = re.compile(r'(?:^|["\n]|\\n)#(\d+) ([\w.@-]+)')  # message_board.read compact lines
THREADS = re.compile(r"threads? (\d+(?:, \d+)*)")


@dataclass
class Log:
    """One agent's sessions: wall times are epoch seconds."""

    calls: list[tuple[float, int, int, bool]] = field(default_factory=list)  # ts, prompt, output, full
    tools: list[tuple[float, float]] = field(default_factory=list)  # measured (start, end)
    texts: list[tuple[float, str, bool]] = field(default_factory=list)  # ts, text, is a prompt


def _ts(value) -> float:
    if isinstance(value, int | float):
        return value / 1000  # Pi's epoch milliseconds
    return datetime.fromisoformat(value).timestamp()


def entries(path: Path):
    """The timestamped JSON objects of a JSON-lines file (a session, legion's event log)."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("timestamp") is not None:
            yield entry


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(_text(b.get("text", b.get("content")) or "") for b in content or ()
                     if isinstance(b, dict))


def pi(paths: list[Path]) -> Log:
    """Pi sessions: assistant `usage` per call, `compaction` records with their own usage, and
    each toolResult's `durationMs` (its end is the entry's time)."""
    log = Log()
    for path in paths:
        called: dict[str, tuple[float, bool]] = {}  # toolCallId -> (call time, a blocked wait)
        for e in entries(path):
            ts, m = _ts(e["timestamp"]), e.get("message") or {}
            usage = e.get("usage") if e.get("type") == "compaction" else m.get("usage")
            if usage:
                prompt = sum(int(usage.get(k) or 0) for k in ("input", "cacheRead", "cacheWrite"))
                log.calls.append((ts, prompt, int(usage.get("output") or 0),
                                  e.get("type") == "compaction"))
            if m.get("role") == "assistant":
                for b in m.get("content") or ():
                    if isinstance(b, dict) and b.get("type") == "toolCall":
                        called[b.get("id")] = (ts, WAIT in json.dumps(b.get("arguments")))
            elif m.get("role") == "toolResult":
                start, wait = called.get(m.get("toolCallId"), (ts, False))
                if (ms := m.get("durationMs")) is not None:
                    start = ts - float(ms) / 1000
                if not wait:
                    log.tools.append((start, ts))
                log.texts.append((ts, _text(m.get("content")), False))
            elif m.get("role") == "user":
                log.texts.append((ts, _text(m.get("content")), True))
    return log


def codex(paths: list[Path]) -> Log:
    """Codex rollouts: `token_count` closes each model call (`last_token_usage`, whose input
    includes the cached tokens); a tool runs from its call item to its output item."""
    log = Log()
    for path in paths:
        called: dict[str, tuple[float, bool]] = {}
        total = None
        for e in entries(path):
            ts, p = _ts(e["timestamp"]), e.get("payload") or {}
            kind = p.get("type")
            if kind == "token_count":
                info = p.get("info") or {}
                u = info.get("last_token_usage")
                if u and info.get("total_token_usage") != total:  # repeated counts: one call
                    total = info.get("total_token_usage")
                    log.calls.append((ts, int(u.get("input_tokens") or 0),
                                      int(u.get("output_tokens") or 0), False))
            elif e.get("type") == "compacted" or kind == "context_compacted":
                log.calls.append((ts, 0, 0, True))  # no usage recorded for the summary call
            elif e.get("type") != "response_item":
                continue
            elif kind in ("function_call", "custom_tool_call", "local_shell_call"):
                args = p.get("arguments") or p.get("input") or p.get("action")
                called[p.get("call_id")] = (ts, WAIT in json.dumps(args))
            elif kind in ("function_call_output", "custom_tool_call_output"):
                start, wait = called.pop(p.get("call_id"), (ts, False))
                if not wait:
                    log.tools.append((start, ts))
                log.texts.append((ts, _text(p.get("output")), False))
            elif kind == "message" and p.get("role") == "user":
                log.texts.append((ts, _text(p.get("content")), True))
    return log


def claude_code(paths: list[Path]) -> Log:
    """Claude Code sessions: one assistant entry per content block, so a call (`message.id`)
    is counted once with its largest output; a tool runs from its tool_use to its tool_result.
    Sidechains (Task subagents) are left out."""
    log, calls, called, done = Log(), {}, {}, set()
    for path in paths:
        if "subagents" in path.parts:
            continue  # shortcut: a Task subagent's own clock is not replayed; add it if one is used
        for e in entries(path):
            if e.get("isSidechain"):
                continue
            ts, m = _ts(e["timestamp"]), e.get("message") or {}
            if e.get("type") == "system" and e.get("subtype") == "compact_boundary":
                log.calls.append((ts, 0, 0, True))  # no usage recorded for the summary call
            elif e.get("type") == "assistant":
                u = m.get("usage") or {}
                prompt = sum(int(u.get(k) or 0) for k in (
                    "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                key = m.get("id") or id(e)
                old = calls.get(key, (ts, prompt, 0, False))
                calls[key] = (max(ts, old[0]), prompt,
                                                max(int(u.get("output_tokens") or 0), old[2]), False)
                for b in m.get("content") or ():
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        called.setdefault(b.get("id"), (ts, WAIT in json.dumps(b.get("input"))))
            elif e.get("type") == "user":
                content = m.get("content")
                blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
                for b in blocks or ():
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        log.texts.append((ts, b.get("text") or "", True))
                    elif b.get("type") == "tool_result" and b.get("tool_use_id") not in done:
                        done.add(b.get("tool_use_id"))  # a resumed session repeats its history
                        start, wait = called.get(b.get("tool_use_id"), (ts, False))
                        if not wait:
                            log.tools.append((start, ts))
                        log.texts.append((ts, _text(b.get("content")), False))
    log.calls += calls.values()
    return log


PARSERS = {"pi": pi, "codex": codex, "claude-code": claude_code}


def read(harness: str, sessions: Path) -> Log:
    """An agent's `harness/sessions` folder, never through a link out of it."""
    paths = sorted(p for p in sessions.glob(GLOBS[harness])
                   if safe_file(sessions, p.relative_to(sessions)))
    return PARSERS[harness](paths)


def board(path: Path | None) -> list[dict]:
    """The board export's messages (board.jsonl)."""
    if path is None:
        return []
    return [entry["message"] for entry in map(json.loads, path.read_text().splitlines())
            if isinstance(entry.get("message"), dict)]


def _sender(m: dict) -> str | None:
    return (m.get("sender") or {}).get("external_id")


def received(text: str, prompt: bool, ts: float, me: str, messages: dict[int, dict]) -> set[int]:
    """The board messages `text` shows the agent: in a tool result, every message by id (as
    msgboard serializes it, or a compact `#id sender` line); in a prompt, those its notice line
    names. A notice names senders and threads, not messages: each named sender's newest message
    in the thread, created before the prompt (approximate)."""
    if not prompt:
        found = {int(i) for i in MESSAGE.findall(text)}
        found |= {int(i) for i, who in COMPACT.findall(text)
                  if _sender(messages.get(int(i)) or {}) == who.lstrip("@")}
        return {i for i in found if i in messages and _sender(messages[i]) != me}
    if NOTICE_HEAD not in text:
        return set()
    senders, out = {_sender(m) for m in messages.values()}, set()
    for part in text.split(NOTICE_HEAD, 1)[1].split("\n", 1)[0].split("; "):
        threads = {int(t) for t in re.findall(r"\d+", THREADS.search(part).group(1))} \
            if THREADS.search(part) else set()
        names = {w.lstrip("@") for w in re.findall(r"@?[\w.-]+", part)} & senders
        if not threads and not names:
            continue
        newest: dict[tuple, dict] = {}
        for m in messages.values():
            who, thread = _sender(m), m.get("thread_id") or m["id"]
            if who == me or m["created_at"] > ts or (threads and thread not in threads) or (
                    names and who not in names):
                continue
            if (thread, who) not in newest or m["created_at"] > newest[thread, who]["created_at"]:
                newest[thread, who] = m
        out |= {m["id"] for m in newest.values()}
    return out


def _union(intervals):
    """Disjoint (start, end) blocks covering the intervals."""
    blocks: list[list[float]] = []
    for start, end in sorted(intervals):
        if blocks and start <= blocks[-1][1]:
            blocks[-1][1] = max(blocks[-1][1], end)
        else:
            blocks.append([start, end])
    return blocks


def derive(logs: dict[str, Log], messages: list[dict], parents: dict[str, str] | None = None,
           prefill_rate: float = PREFILL_RATE, decode_rate: float = DECODE_RATE) -> dict:
    """Replay every agent's log in wall-clock order under the five rules. `parents`: each
    spawned agent's parent. Returns the latency, each agent's clock and the critical agent."""
    by_id = {m["id"]: m for m in messages if isinstance(m.get("id"), int)}
    # (wall ts, agent, seconds to add, or (sender, sent at) to catch up with)
    items: list[tuple[float, str, float | tuple[str, float]]] = []
    for name, log in logs.items():
        prev = 0
        for ts, prompt, out, full in sorted(log.calls):
            if not (prompt or full):
                continue  # a call without usage (an error, a synthetic message)
            n_in = prompt if full or prompt < prev else prompt - prev
            prev = 0 if full else prompt
            items.append((ts, name, n_in / prefill_rate + out / decode_rate))
        items += [(end, name, end - start) for start, end in _union(log.tools)]
        for ts, text, prompt in log.texts:
            for i in received(text, prompt, ts, name, by_id):
                items.append((ts, name, (_sender(by_id[i]), by_id[i]["created_at"])))
    for child, parent in (parents or {}).items():
        if child not in logs or parent not in logs:
            continue
        # spawned when the parent's spawn tool returned the child's name, else when it started
        spawned = min((ts for ts, text, prompt in logs[parent].texts
                       if not prompt and f'"{child}"' in text),
                      default=min((i[0] for i in items if i[1] == child), default=None))
        if spawned is not None:
            items.append((spawned, child, (parent, spawned)))
    clock = dict.fromkeys(logs, 0.0)
    history: dict[str, tuple[list[float], list[float]]] = {n: ([], []) for n in logs}
    for ts, name, step in sorted(items, key=lambda i: (i[0], isinstance(i[2], tuple))):
        if isinstance(step, tuple):
            walls, clocks = history.get(step[0], ([], []))
            n = bisect_right(walls, step[1])
            clock[name] = max(clock[name], clocks[n - 1] if n else 0.0)
        else:
            clock[name] += step
        history[name][0].append(ts)
        history[name][1].append(clock[name])
    critical = max(clock, key=clock.get, default=None)
    return {"latency_s": round(clock[critical], 3) if critical else None,
            "critical_agent": critical,
            "agents": {n: round(c, 3) for n, c in sorted(clock.items())},
            "prefill_rate": prefill_rate, "decode_rate": decode_rate}

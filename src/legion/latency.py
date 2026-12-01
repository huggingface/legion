"""Derived latency of a run (docs/export.md "Derived latency"): the agents' raw harness sessions
replayed under the five rules of Avalon-M1, Appendix C.2 (https://www.gr.inc/avalonm1.pdf):
time at reference serving speeds, so queueing and batching do not change it.

1. Each agent has its own clock. A model call adds n_in / prefill_rate + n_out / decode_rate:
   n_out is its output (reasoning included), n_in the prompt tokens new to its context (the
   prompt minus the previous call's in the same session file; the whole prompt on the file's
   first call, after a compaction, or when the prompt shrank). A compaction call is charged in
   full.
2. A tool call adds its measured execution time; overlapping tools add the union of their
   intervals.
3. Waiting is free: idle time between turns and `message_board.wait` calls add nothing.
4. A spawned agent starts at its parent's clock at the spawn. An agent shown a board message (in
   a tool result, or named by a loop prompt's notices) or prompted with `spawn.prompt` moves its
   clock to the sender's clock at the send, if that is later.
5. The run's latency is the largest clock; the agent that holds it is the critical one.

Two passes, so a run of many large sessions fits in memory:
- pass 1 (`summarize`), per agent: stream its session files and keep only a summary (format
  below), never their text. `summarize_all` runs agents in a process pool.
- pass 2 (`derive`): index the board once, merge the summaries in wall-clock order, and apply
  the rules at the given rates.

The summary's format, `legion-latency/1`, is specified in docs/export.md ("How it is computed").
"""

from __future__ import annotations

import contextlib
import json
import math
import multiprocessing
import os
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from legion.controller.loop import NOTICE_HEAD
from legion.redact import safe_file

FORMAT = "legion-latency/1"
PREFILL_RATE = 15_000.0  # tokens/s, the paper's constants
DECODE_RATE = 50.0
POOL_MIN = 8  # agents: fewer are summarized in this process (a pool costs more than it saves)
POOL_MAX = 16  # processes: each holds one agent's state; more barely speeds pass 1 up
WAIT = "message_board.wait"  # a blocked wait for board messages: free (rule 3)
SUBAGENT_TOOLS = ("Task", "Agent")  # Claude Code: their sidechain's calls are charged instead
BAD = (TypeError, ValueError, AttributeError, KeyError, IndexError)  # an unreadable line or field
# a board message as msgboard serializes it (also JSON-escaped inside a tool's output)
MESSAGE = re.compile(r'\\*"id\\*":\s*(\d+),\s*\\*"channel_id\\*":\s*\d+,\s*\\*"seq\\*"')
COMPACT = re.compile(r'(?:^|["\n]|\\n)#(\d+) @?([\w.-]+)')  # message_board.read compact lines
NAME = re.compile(r'\\*"name\\*":\s*\\*"([\w.-]+)')  # spawn.spawn's ack
COMMAND = re.compile(r"legion-tool\s+([\w.]+)")  # the legion tool a command runs (the first)
TARGET = re.compile(r'\\*"agent\\*":\s*\\*"([\w.-]+)')  # spawn.prompt's argument
THREADS = re.compile(r"threads? (\d+(?:, \d+)*)")


def _ts(value) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return value / 1000  # Pi's epoch milliseconds
    return datetime.fromisoformat(value).timestamp()


def _int(value) -> int:
    return int(value or 0)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(_text(b.get("text", b.get("content")) or "") for b in content or ()
                     if isinstance(b, dict))


def entries(path: Path, bad: list[int] | None = None):
    """The timestamped JSON objects of a JSON-lines file (a session, legion's event log), read
    line by line; a line that is not a JSON object is counted in `bad[0]`."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:
                entry = None
            if not isinstance(entry, dict):
                if bad is not None and line.strip():
                    bad[0] += 1
                continue
            if entry.get("timestamp") is not None:
                yield entry


class _Pass1:
    """One agent's summary as its sessions are read."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, int, int, bool, object]] = []  # ts, prompt, out, full, chain
        self.tools: list[tuple[float, float]] = []
        self.events: list[dict] = []
        self.bad = [0]

    @staticmethod
    def kind(name, args) -> tuple | None:
        """What a tool call is to the rules: a wait, a spawn, a report (`sent`), or plain."""
        if name in SUBAGENT_TOOLS:
            return ("wait",)
        text = args if isinstance(args, str) else json.dumps(args)
        if not (m := COMMAND.search(text)):  # by the command run, not words in its arguments
            return None
        if m.group(1) == WAIT:
            return ("wait",)
        if m.group(1) == "spawn.prompt" and (to := TARGET.search(text, m.end())):
            return ("sent", to.group(1))
        return ("spawn",) if m.group(1) == "spawn.spawn" else None

    def tool(self, start: float, end: float, kind: tuple | None, text: str) -> None:
        if kind != ("wait",):
            self.tools.append((start, end))
        if kind and kind[0] == "sent":
            self.events.append({"type": "sent", "ts": end, "to": kind[1]})
        if kind == ("spawn",):
            self.events += [{"type": "spawned", "ts": end, "child": c} for c in NAME.findall(text)]
        ids = sorted({int(i) for i in MESSAGE.findall(text)})
        refs = sorted({(int(i), who) for i, who in COMPACT.findall(text)})
        if ids or refs:
            self.events.append({"type": "seen", "ts": end, "ids": ids, "refs": [list(r) for r in refs]})

    def prompt(self, ts: float, text: str) -> None:
        event = {"type": "prompt", "ts": ts}
        if NOTICE_HEAD in text:
            event["notice"] = text.split(NOTICE_HEAD, 1)[1].split("\n", 1)[0]
        self.events.append(event)

    def summary(self, agent: str, harness: str, parent: str | None) -> list[dict]:
        records, prev = [], {}
        for ts, prompt, out, full, chain in sorted(self.calls, key=lambda c: c[0]):
            if not (prompt or full):
                continue  # a call without usage (an error, a synthetic message)
            last = prev.get(chain, 0)
            new = prompt if full or prompt < last else prompt - last
            prev[chain] = 0 if full else prompt
            if new or out:
                records.append({"type": "call", "ts": ts, "new": new, "out": out})
        blocks: list[list[float]] = []
        for start, end in sorted(self.tools):
            if blocks and start <= blocks[-1][1]:
                blocks[-1][1] = max(blocks[-1][1], end)
            else:
                blocks.append([start, end])
        records += [{"type": "tool", "ts": end, "start": start} for start, end in blocks]
        records += self.events
        records.sort(key=lambda r: r["ts"])
        return [{"format": FORMAT, "agent": agent, "harness": harness, "parent": parent,
                 "skipped": self.bad[0]}, *records]


def pi(paths: list[Path], s: _Pass1) -> None:
    """Pi sessions: assistant `usage` per call, `compaction` records with their own usage, and
    each toolResult's `durationMs` (its end is the entry's time)."""
    for path in paths:
        called: dict[str, tuple[float, tuple | None]] = {}
        for e in entries(path, s.bad):
            try:
                ts, m = _ts(e["timestamp"]), e.get("message") or {}
                usage = e.get("usage") if e.get("type") == "compaction" else m.get("usage")
                if usage:
                    prompt = sum(_int(usage.get(k)) for k in ("input", "cacheRead", "cacheWrite"))
                    s.calls.append((ts, prompt, _int(usage.get("output")),
                                    e.get("type") == "compaction", path))
                if m.get("role") == "assistant":
                    for b in m.get("content") or ():
                        if isinstance(b, dict) and b.get("type") == "toolCall":
                            called[b.get("id")] = (ts, s.kind(b.get("name"), b.get("arguments")))
                elif m.get("role") == "toolResult":
                    start, kind = called.get(m.get("toolCallId"), (ts, None))
                    if (ms := m.get("durationMs")) is not None:
                        start = ts - float(ms) / 1000
                    s.tool(start, ts, kind, _text(m.get("content")))
                elif m.get("role") == "user":
                    s.prompt(ts, _text(m.get("content")))
            except BAD:
                s.bad[0] += 1


def codex(paths: list[Path], s: _Pass1) -> None:
    """Codex rollouts: `token_count` closes each model call (`last_token_usage`, whose input
    includes the cached tokens); a tool runs from its call item to its output item."""
    for path in paths:
        called: dict[str, tuple[float, tuple | None]] = {}
        total = None
        for e in entries(path, s.bad):
            try:
                ts, p = _ts(e["timestamp"]), e.get("payload") or {}
                kind = p.get("type")
                if kind == "token_count":
                    info = p.get("info") or {}
                    u = info.get("last_token_usage")
                    if u and info.get("total_token_usage") != total:  # repeated counts: one call
                        total = info.get("total_token_usage")
                        s.calls.append((ts, _int(u.get("input_tokens")),
                                        _int(u.get("output_tokens")), False, path))
                elif e.get("type") == "compacted" or kind == "context_compacted":
                    s.calls.append((ts, 0, 0, True, path))  # no usage recorded for the summary
                elif e.get("type") != "response_item":
                    continue
                elif kind in ("function_call", "custom_tool_call", "local_shell_call"):
                    args = p.get("arguments") or p.get("input") or p.get("action")
                    called[p.get("call_id")] = (ts, s.kind(p.get("name"), args))
                elif kind in ("function_call_output", "custom_tool_call_output"):
                    start, tool = called.pop(p.get("call_id"), (ts, None))
                    s.tool(start, ts, tool, _text(p.get("output")))
                elif kind == "message" and p.get("role") == "user":
                    s.prompt(ts, _text(p.get("content")))
            except BAD:
                s.bad[0] += 1


def claude_code(paths: list[Path], s: _Pass1) -> None:
    """Claude Code sessions: one assistant entry per content block, so a call (`message.id`) is
    counted once with its largest output; a tool runs from its tool_use to its tool_result. A
    Task subagent's calls (its sidechain) are charged as calls of their own context and its tools
    as the agent's tools, so the Task tool's own wall time is not counted."""
    calls: dict = {}
    called: dict = {}
    done: set = set()
    for path in paths:
        for e in entries(path, s.bad):
            try:
                ts, m = _ts(e["timestamp"]), e.get("message") or {}
                side = e.get("isSidechain") or "subagents" in path.parts
                chain = ("side", e.get("agentId") or path) if side else path
                if e.get("type") == "system" and e.get("subtype") == "compact_boundary":
                    s.calls.append((ts, 0, 0, True, chain))  # no usage recorded for the summary
                elif e.get("type") == "assistant":
                    u = m.get("usage") or {}
                    prompt = sum(_int(u.get(k)) for k in (
                        "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                    key = str(m.get("id") or id(e))
                    old = calls.get(key, (ts, prompt, 0, False, chain))
                    calls[key] = (max(ts, old[0]), prompt,
                                  max(_int(u.get("output_tokens")), old[2]), False, old[4])
                    for b in m.get("content") or ():
                        if isinstance(b, dict) and b.get("type") == "tool_use":
                            called.setdefault(b.get("id"), (ts, s.kind(b.get("name"), b.get("input"))))
                elif e.get("type") == "user":
                    content = m.get("content")
                    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
                    for b in blocks or ():
                        if not isinstance(b, dict):
                            continue
                        if b.get("type") == "text" and not side:  # a sidechain's is the Task's
                            s.prompt(ts, b.get("text") or "")
                        elif b.get("type") == "tool_result" and b.get("tool_use_id") not in done:
                            done.add(b.get("tool_use_id"))  # a resumed session repeats its history
                            start, kind = called.get(b.get("tool_use_id"), (ts, None))
                            s.tool(start, ts, kind, _text(b.get("content")))
            except BAD:
                s.bad[0] += 1
    s.calls += calls.values()


PARSERS = {"pi": pi, "codex": codex, "claude-code": claude_code}


def summarize(agent: str, harness: str, sessions: Path, glob: str,
              events: Path | None = None) -> list[dict]:
    """Pass 1: an agent's summary from its `harness/sessions` folder (the session files `glob`
    names, never through a link out of it) and, for its parent, legion's event log."""
    s = _Pass1()
    paths = sorted(p for p in sessions.glob(glob) if safe_file(sessions, p.relative_to(sessions)))
    PARSERS[harness](paths, s)
    parent = next((e["data"]["parent"] for e in entries(events)
                   if isinstance(e.get("data"), dict) and e["data"].get("parent")),
                  None) if events else None
    return s.summary(agent, harness, parent)


def _summarize(job: tuple) -> list[dict]:
    try:
        return summarize(*job)
    except Exception as exc:
        raise RuntimeError(f"{job[0]}: {type(exc).__name__}: {exc}") from exc  # name the agent


def cpus() -> int:
    """The CPUs this process may use: its affinity, within a cgroup v2 CPU quota."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    with contextlib.suppress(OSError, ValueError):  # no cgroup v2, or no quota ("max")
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        n = min(n, math.ceil(int(quota) / int(period)))
    return max(n, 1)


def summarize_all(jobs: list[tuple]) -> list[list[dict]]:
    """Every agent's summary: `jobs` are `summarize`'s arguments; a process pool for many."""
    if len(jobs) < POOL_MIN:
        return [_summarize(job) for job in jobs]
    # forkserver: the export's process has threads (Hub clients), which fork() can deadlock
    with ProcessPoolExecutor(min(len(jobs), cpus(), POOL_MAX),
                             mp_context=multiprocessing.get_context("forkserver")) as pool:
        return list(pool.map(_summarize, jobs, chunksize=4))


def dumps(summary: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in summary)


class Board:
    """The board export (board.jsonl), indexed once: each message's sender, time and thread, and
    each sender's times overall and per thread, sorted for bisect."""

    def __init__(self, path: Path | None) -> None:
        self.messages: dict[int, tuple[str, float]] = {}
        self.times: dict[tuple, list[float]] = defaultdict(list)  # (sender,) or (thread, sender)
        self.threads: dict[int, set[str]] = defaultdict(set)
        self.skipped = 0
        with path.open(encoding="utf-8", errors="replace") if path else open(os.devnull) as f:
            for line in f:
                self._add(line)
        for times in self.times.values():
            times.sort()

    def _add(self, line: str) -> None:
        try:
            m = json.loads(line)["message"]
            sender, at = (m.get("sender") or {}).get("external_id"), float(m["created_at"])
            thread, mid = int(m.get("thread_id") or m["id"]), int(m["id"])
            if not isinstance(sender, str):
                return  # a person or an unnamed sender: no clock to catch up with
            self.messages[mid] = (sender, at)
            self.times[sender,].append(at)
            self.times[thread, sender].append(at)
            self.threads[thread].add(sender)
        except BAD:
            self.skipped += bool(line.strip())

    def newest(self, key: tuple, ts: float) -> float | None:
        times = self.times.get(key, ())
        n = bisect_right(times, ts)
        return times[n - 1] if n else None

    def notice(self, line: str, ts: float, me: str):
        """(sender, created_at) of what a notice line names. A notice names senders and threads,
        not messages: each named sender's newest message in the thread before the prompt."""
        for part in line.split("; "):
            m = THREADS.search(part)
            threads = [int(t) for t in re.findall(r"\d+", m.group(1))] if m else []
            names = {w.lstrip("@") for w in re.findall(r"@?[\w.-]+", part)}
            keys = [(s,) for s in names if (s,) in self.times]
            if threads:  # the named senders in each thread, else everyone in it
                keys = [(t, s) for t in threads
                        for s in (names & self.threads.get(t, set()) or self.threads.get(t, ()))]
            for key in keys:
                if key[-1] != me and (at := self.newest(key, ts)) is not None:
                    yield key[-1], at


def _newest(ts: float, me: str, hits) -> list[tuple]:
    """One catch-up per sender, to its newest message: a clock never goes back, so older ones
    from the same sender cannot raise it."""
    return [(ts, me, hit) for hit in dict(sorted(hits, key=lambda h: h[1])).items()]


def derive(summaries: list[list[dict]], board: Board | None = None,
           prefill_rate: float = PREFILL_RATE, decode_rate: float = DECODE_RATE) -> dict:
    """Pass 2: merge the summaries in wall-clock order under the five rules. Returns the
    latency, each agent's clock and the critical agent."""
    if not (prefill_rate > 0 and decode_rate > 0):
        raise ValueError("the prefill and decode rates must be positive")
    if formats := {s[0].get("format") for s in summaries} - {FORMAT}:
        raise ValueError(f"unknown summary format {sorted(map(str, formats))}, not {FORMAT}")
    board = board or Board(None)
    heads = {s[0]["agent"]: s[0] for s in summaries}
    prompts = {s[0]["agent"]: [r["ts"] for r in s[1:] if r["type"] == "prompt"] for s in summaries}
    spawned = {}  # child -> spawn time, from its parent's spawn result
    # (wall ts, agent, seconds to add, or (sender, sent at) to catch up with)
    items: list[tuple[float, str, float | tuple[str, float]]] = []
    for summary in summaries:
        me = summary[0]["agent"]
        for r in summary[1:]:
            ts, kind = r["ts"], r["type"]
            if kind == "call":
                items.append((ts, me, r["new"] / prefill_rate + r["out"] / decode_rate))
            elif kind == "tool":
                items.append((ts, me, ts - r["start"]))
            elif kind == "prompt" and r.get("notice"):
                items += _newest(ts, me, board.notice(r["notice"], ts, me))
            elif kind == "seen":
                found = [board.messages.get(i) for i in r["ids"]]
                found += [m for i, who in r["refs"] if (m := board.messages.get(i)) and m[0] == who]
                items += _newest(ts, me, (m for m in found if m and m[0] != me))
            elif kind == "spawned" and heads.get(r["child"], {}).get("parent") == me:
                spawned.setdefault(r["child"], ts)
            elif kind == "sent" and r["to"] in prompts:
                times = prompts[r["to"]]  # it arrives as the target's next prompt
                if (n := bisect_left(times, ts)) < len(times):
                    items.append((times[n], r["to"], (me, ts)))
    for summary in summaries:
        child, parent = summary[0]["agent"], summary[0].get("parent")
        start = spawned.get(child, math.inf)
        if len(summary) > 1:  # no spawn result, or one after the child began: its first event
            start = min(start, summary[1]["ts"] - 1e-6)
        if parent in heads and start < math.inf:
            items.append((start, child, (parent, start)))
    clock = dict.fromkeys(heads, 0.0)
    history: dict[str, tuple[list[float], list[float]]] = {n: ([], []) for n in heads}
    for ts, name, step in sorted(items, key=lambda i: (i[0], isinstance(i[2], tuple))):
        if isinstance(step, tuple):
            walls, clocks = history.get(step[0], ((), ()))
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

"""Derived latency of a run: the agents' raw harness sessions replayed under the five rules of
Avalon-M1, Appendix C.2. The rules, what each harness records and the summary format
(`legion-latency/1`) are in docs/export.md, "Derived latency".

Two passes, so a run of many large sessions fits in memory:
- pass 1 (`summarize`), per agent: stream its session files and keep only a summary, never
  their text. The worker records it after every burst (`Recorder`, reading only new lines), and
  `summarize` uses that record while it still matches the sessions. `summarize_all` runs agents
  in a process pool.
- pass 2 (`derive`): index the board, link causal steps across agents, and replay the graph at
  the given rates.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import math
import multiprocessing
import os
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from legion.controller.loop import NOTICE_HEAD
from legion.redact import safe_file

FORMAT = "legion-latency/1"
SELECTOR = "_selector"
RECORD = "latency.jsonl"  # the summary the worker records in the agent's harness home
MISSING_SESSIONS = ".sessions-incomplete"  # session files the harness could not keep
REPLAY_VERSION = 4  # normalize shell argv in Codex JSON-string arguments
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
MORE = re.compile(r"\+\d+ more")
FINAL_BARRIER_REASONS = frozenset({"quiet", "agents_done", "max_rounds", "agent_output_tokens", "agent_usd"})
_UNSET = object()
# harnesses whose sessions pass 1 replays; Antigravity's are SQLite files, not JSON lines, so its
# agents count as missing sessions (the run's latency is then a lower bound)
REPLAYED = ("pi", "codex", "claude-code")
CODEX_ROLLOUT = "**/rollout-*.jsonl"


def session_harness(harness: str, sessions: Path) -> str:
    """Codex rollouts keep their names even in the legacy Pi session directory."""
    if harness == "pi" and any(safe_file(sessions, p.relative_to(sessions))
                               for p in sessions.glob(CODEX_ROLLOUT)):
        return "codex"
    return harness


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


def entries(lines, bad: list[int] | None = None):
    """The timestamped JSON objects of JSON lines (an open file, a list); a line that is not a
    JSON object is counted in `bad[0]`."""
    for line in lines:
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
    """One agent's summary as its session lines are fed in, in any number of steps."""

    def __init__(self, harness: str) -> None:
        self.feed = {"pi": self.pi, "codex": self.codex, "claude-code": self.claude_code}[harness]
        self.calls: list[tuple[float, int, int, bool, object]] = []  # ts, prompt, out, full, chain
        self.merged: dict[str, tuple] = {}  # Claude Code: a call per message.id
        self.called: dict = {}  # a tool call's id -> (its start, kind)
        self.done: set = set()  # Claude Code: tool results already counted
        self.totals: dict = {}  # Codex: each rollout's last token total
        self.tool_starts: dict[Path, float] = {}  # Codex: tools emitted by the call being counted
        self.tools: list[tuple[float, float]] = []
        self.events: list[dict] = []
        self.bad = [0]

    @staticmethod
    def kind(name, args) -> tuple | None:
        """What a tool call is to the rules: a wait, a spawn, a report (`sent`), or plain."""
        if name in SUBAGENT_TOOLS:
            return ("wait",)
        text = args if isinstance(args, str) else json.dumps(args)
        if isinstance(args, str) and args.lstrip().startswith("{"):
            try:
                args = json.loads(args)
            except ValueError:
                pass  # a plain shell command can also start with a brace
        argv = args.get("command") if isinstance(args, dict) else None
        if isinstance(argv, list) and all(isinstance(arg, str) for arg in argv):
            text = " ".join(argv) + " " + text
        if not (m := COMMAND.search(text)):  # by the command run, not words in its arguments
            return None
        if m.group(1) == WAIT:
            return ("wait",)
        if m.group(1) == "message_board.post":
            return ("post",)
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
        if kind == ("post",) and ids:
            self.events.append({"type": "posted", "ts": end, "ids": ids})
        if ids or refs:
            self.events.append({"type": "seen", "ts": end, "ids": ids, "refs": [list(r) for r in refs]})

    def prompt(self, ts: float, text: str) -> None:
        event = {"type": "prompt", "ts": ts}
        notices = [part.split("\n", 1)[0] for part in text.split(NOTICE_HEAD)[1:]]
        if notices:
            event["notice"] = notices[0]
        if len(notices) > 1:
            event["notices"] = notices
        self.events.append(event)

    def entry(self, path: Path, e: dict) -> None:
        """One session entry; an unreadable one is counted, never raised."""
        try:
            self.feed(path, _ts(e["timestamp"]), e)
        except BAD:
            self.bad[0] += 1

    def pi(self, path: Path, ts: float, e: dict) -> None:
        """Pi: assistant `usage` per call, `compaction` records with their own usage, and each
        toolResult's `durationMs` (its end is the entry's time)."""
        m = e.get("message") or {}
        usage = e.get("usage") if e.get("type") == "compaction" else m.get("usage")
        if usage:
            prompt = sum(_int(usage.get(k)) for k in ("input", "cacheRead", "cacheWrite"))
            self.calls.append((ts, prompt, _int(usage.get("output")),
                               e.get("type") == "compaction", path))
        if m.get("role") == "assistant":
            for b in m.get("content") or ():
                if isinstance(b, dict) and b.get("type") == "toolCall":
                    self.called[path, b.get("id")] = (ts, self.kind(b.get("name"), b.get("arguments")))
        elif m.get("role") == "toolResult":
            start, kind = self.called.pop((path, m.get("toolCallId")), (ts, None))
            if (ms := m.get("durationMs")) is not None:
                start = ts - float(ms) / 1000
            self.tool(start, ts, kind, _text(m.get("content")))
        elif m.get("role") == "user":
            self.prompt(ts, _text(m.get("content")))

    def codex(self, path: Path, ts: float, e: dict) -> None:
        """Codex: `token_count` closes each model call (`last_token_usage`, whose input
        includes the cached tokens); a tool runs from its call item to its output item."""
        p = e.get("payload") or {}
        kind = p.get("type")
        if kind == "token_count":
            info = p.get("info") or {}
            u = info.get("last_token_usage")
            total = info.get("total_token_usage")
            if u and (total is None or total != self.totals.get(path, _UNSET)):
                self.totals[path] = total
                completed = min(ts, self.tool_starts.pop(path, ts))
                self.calls.append((completed, _int(u.get("input_tokens")), _int(u.get("output_tokens")),
                                   False, path))
        elif e.get("type") == "compacted" or kind == "context_compacted":
            self.tool_starts.pop(path, None)
            self.calls.append((ts, 0, 0, True, path))  # no usage recorded for the summary call
        elif e.get("type") != "response_item":
            return
        elif kind in ("function_call", "custom_tool_call", "local_shell_call"):
            args = p.get("arguments") or p.get("input") or p.get("action")
            self.tool_starts.setdefault(path, ts)
            self.called[path, p.get("call_id") or p.get("id")] = (ts, self.kind(p.get("name"), args))
        elif kind in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            start, tool = self.called.pop((path, p.get("call_id") or p.get("id")), (ts, None))
            self.tool(start, ts, tool, _text(p.get("output")))
        elif kind == "message" and p.get("role") == "user":
            self.tool_starts.pop(path, None)
            self.prompt(ts, _text(p.get("content")))

    def claude_code(self, path: Path, ts: float, e: dict) -> None:
        """Claude Code: one assistant entry per content block, so a call (`message.id`) is
        counted once with its largest output; a tool runs from its tool_use to its tool_result.
        A Task subagent's calls (its sidechain) are charged as calls of their own context and its
        tools as the agent's tools, so the Task tool's own wall time is not counted. A resumed
        session's repeated history counts once, in the one main conversation whatever its file."""
        m = e.get("message") or {}
        side = e.get("isSidechain") or "subagents" in path.parts
        chain = ("side", e.get("agentId") or path) if side else None
        if e.get("type") == "system" and e.get("subtype") == "compact_boundary":
            self.calls.append((ts, 0, 0, True, chain))  # no usage recorded for the summary call
        elif e.get("type") == "assistant":
            u = m.get("usage") or {}
            prompt = sum(_int(u.get(k)) for k in (
                "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            key = m.get("id") or object()  # no id: a call of its own
            old = self.merged.get(key, (ts, prompt, 0, False, chain))
            self.merged[key] = (min(ts, old[0]), prompt,
                                max(_int(u.get("output_tokens")), old[2]), False, old[4])
            for b in m.get("content") or ():
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in self.done:
                    self.called.setdefault(b.get("id"), (ts, self.kind(b.get("name"), b.get("input"))))
        elif e.get("type") == "user":
            content = m.get("content")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for b in blocks or ():
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and not side:  # a sidechain's is the Task's
                    self.prompt(ts, b.get("text") or "")
                elif b.get("type") == "tool_result" and b.get("tool_use_id") not in self.done:
                    self.done.add(b.get("tool_use_id"))
                    start, kind = self.called.pop(b.get("tool_use_id"), (ts, None))
                    self.tool(start, ts, kind, _text(b.get("content")))

    def summary(self, agent: str, harness: str) -> list[dict]:
        records, prev = [], {}
        calls = sorted([*self.calls, *self.merged.values()], key=lambda c: c[0])
        for ts, prompt, out, full, chain in calls:
            if not (prompt or out or full):
                continue  # a call without usage (an error, a synthetic message)
            last = prev.get(chain, 0)
            new = prompt if full else incremental_prefill(prompt, last)
            prev[chain] = 0 if full else prompt
            if new or out:
                records.append({"type": "call", "ts": ts, "new": new, "out": out})
        blocks: list[list[float]] = []
        for start, end in sorted(self.tools):
            if blocks and start <= blocks[-1][1]:
                blocks[-1][1] = max(blocks[-1][1], end)
            else:
                blocks.append([start, end])
        boundaries = sorted({r["ts"] for r in self.events})
        for start, end in blocks:
            cuts = boundaries[bisect_right(boundaries, start):bisect_left(boundaries, end)]
            records += [{"type": "tool", "ts": right, "start": left}
                        for left, right in zip([start, *cuts], [*cuts, end], strict=True)]
        records += self.events
        records.sort(key=lambda r: r["ts"])
        return [{"format": FORMAT, "agent": agent, "harness": harness, "parent": None,
                 "skipped": self.bad[0]}, *records]


class Recorder:
    """Pass 1 kept up to date: each `update()` reads only the session lines added since the last
    one. The worker keeps one per agent and records its summary after every burst; `summarize`
    reads a finished agent with a new one. Either way the same lines give the same summary."""

    def __init__(self, agent: str, harness: str, sessions: Path, glob: str) -> None:
        self.agent, self.harness, self.sessions, self.glob = agent, harness, sessions, glob
        self.state = _Pass1(harness)
        self.read: dict[Path, int] = {}  # bytes read of each session file (whole lines)

    def update(self) -> list[dict]:
        """The summary, after reading what the session files gained (never through a link out of
        their folder). The header's `sources` gives the bytes read of each file, so a reader can
        tell whether the summary still matches the sessions. A file that shrank or went away
        starts the summary over; harness session files only grow, so a same-size rewrite is not
        looked for."""
        root = self.sessions
        if any(not p.is_file() or p.stat().st_size < n for p, n in self.read.items()):
            self.state, self.read = _Pass1(self.harness), {}
        for path in sorted(p for p in root.glob(self.glob) if safe_file(root, p.relative_to(root))):
            with path.open("rb") as f:
                f.seek(self.read.setdefault(path, 0))
                for e in entries(self._lines(path, f), self.state.bad):
                    self.state.entry(path, e)
        summary = self.state.summary(self.agent, self.harness)
        summary[0]["sources"] = {p.relative_to(root).as_posix(): n for p, n in sorted(self.read.items())}
        if safe_file(root.parent, MISSING_SESSIONS):
            summary[0]["missing_sessions"] = True
        summary[0]["replay_version"] = REPLAY_VERSION
        return summary

    def _lines(self, path: Path, f):
        """The file's whole lines from where the last update stopped, one at a time; a line
        still being written waits for the next update."""
        for raw in f:
            if not raw.endswith(b"\n"):
                return
            self.read[path] = self.read.get(path, 0) + len(raw)
            yield raw.decode("utf-8", errors="replace")


def summarize(agent: str, harness: str, sessions: Path, glob: str) -> list[dict]:
    """Pass 1: an agent's summary from its `harness/sessions` folder (the session files `glob`
    names, never through a link out of it): the worker's record while it still matches them
    (`recorded`), else read from them, with a last line that lacks its newline counted in
    `skipped`. Its `parent` is left to the caller (`parent_of`)."""
    detected = session_harness(harness, sessions)
    if detected != harness:
        harness, glob = detected, CODEX_ROLLOUT
    if ((summary := recorded(sessions.parent, glob)) is not None
            and summary[0].get("harness") == harness):
        return summary
    summary = Recorder(agent, harness, sessions, glob).update()
    summary[0]["skipped"] += sum(
        (sessions / name).stat().st_size > n for name, n in summary[0]["sources"].items())
    return summary


def recorded(home: Path, glob: str) -> list[dict] | None:
    """The summary the worker recorded in the harness home `home`, when it still matches the
    session files there (each one's size is what it read); else None, and the sessions are read
    instead (an older run, or sessions that changed after the agent's last turn)."""
    path, sessions = safe_file(home, RECORD), home / "sessions"
    if path is None or not sessions.is_dir():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            summary = [json.loads(line) for line in f]
        sizes = {p.relative_to(sessions).as_posix(): p.stat().st_size for p in sessions.glob(glob)
                 if safe_file(sessions, p.relative_to(sessions))}
        if (summary[0]["format"] == FORMAT and summary[0].get("replay_version") == REPLAY_VERSION
                and summary[0]["sources"] == sizes
                and bool(summary[0].get("missing_sessions")) == bool(safe_file(home, MISSING_SESSIONS))):
            return summary
    except (*BAD, OSError):
        pass
    return None


def parent_of(events: Path) -> str | None:
    """The spawning agent, from legion's event log (`session_started`)."""
    return next((data["parent"] for kind, _, data in _event_records(events)
                 if kind == "session_started" and data.get("parent")), None)


def _event_records(path: Path):
    """Read both a worker's JSONL and the controller's copy of its events."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
                kind, data = entry["type"], entry.get("data", {})
                if kind == "custom":
                    kind = entry.get("customType")
                elif "customType" in data:  # the controller wraps the worker payload
                    kind, data = data["customType"], data["data"]
                if isinstance(data, dict):
                    yield kind, _ts(entry.get("timestamp") or entry["ts"]), data
            except BAD:
                continue


def annotate_prompts(summary: list[dict], path: Path) -> None:
    """Attach exact delivery data to the first session prompt that can carry it."""
    prompts = sorted((r for r in summary[1:] if r.get("type") == "prompt"), key=lambda r: r["ts"])
    times = [r["ts"] for r in prompts]
    deferred, worker_ids, deliveries = set(), set(), []
    for kind, ts, data in _event_records(path):
        pid = data.get("prompt_id")
        if kind == "prompt_deferred":
            if pid:
                deferred.add(pid)
            deferred.update(data.get("prompt_ids") or ())
        elif kind in ("loop_prompt", "loop_wake", "final_round"):
            if kind == "loop_prompt" and pid:
                worker_ids.add(pid)
            ids = data.get("message_ids")
            final = None
            participants = data.get("final_agents" if kind == "loop_prompt" else "agents")
            reason = (data.get("why") or "").removeprefix("final: ") if kind == "loop_prompt" else data.get("reason")
            if participants and reason and data.get("final_id"):
                final = {"agents": participants, "reason": reason, "id": data["final_id"]}
            if ids or final:
                deliveries.append((ts, pid, kind, ids, final))
    for ts, pid, kind, ids, final in deliveries:
        if pid in deferred or (pid in worker_ids and kind != "loop_prompt"):
            continue
        at = bisect_left(times, ts)
        if at == len(prompts):
            continue  # a queued prompt with no session evidence of delivery
        row = prompts[at]
        if ids:
            row["message_ids"] = sorted(set(row.get("message_ids", ())) | set(ids))
        if final:
            row["final"] = final
        if pid:
            row["prompt_ids"] = sorted(set(row.get("prompt_ids", ())) | {pid})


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


def summarize_all(jobs: list[tuple], *, parallel: bool = True):
    """Every agent's summary, yielded in `jobs` order (`summarize`'s arguments) so a caller
    need not hold them all; a process pool for many, at most two summaries per worker ahead
    of the caller."""
    if not parallel or len(jobs) < POOL_MIN:
        yield from map(_summarize, jobs)
        return
    workers = min(len(jobs), cpus(), POOL_MAX)
    # forkserver: the export's process has threads (Hub clients), which fork() can deadlock
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("forkserver")) as pool:
        window: deque = deque()
        for job in jobs:
            window.append(pool.submit(_summarize, job))
            if len(window) > 2 * workers:
                yield window.popleft().result()
        while window:
            yield window.popleft().result()


def dumps(summary: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in summary)


class Board:
    """The board export (board.jsonl), indexed once: each message's sender, time and thread, and
    each sender's times overall and per thread, sorted for bisect."""

    def __init__(self, path: Path | None) -> None:
        self.messages: dict[int, tuple[str, float]] = {}
        self.untracked: set[int] = set()
        self.times: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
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
            identity = m.get("sender") or {}
            sender, at = identity.get("external_id"), float(m["created_at"])
            thread, mid = int(m.get("thread_id") or m["id"]), int(m["id"])
            if not isinstance(sender, str) or (identity.get("identity_type") or identity.get("type")) == "user":
                self.untracked.add(mid)
                return  # a person or an unnamed sender: no clock to catch up with
            self.messages[mid] = (sender, at)
            self.times[sender,].append((at, mid))
            self.times[thread, sender].append((at, mid))
            self.threads[thread].add(sender)
        except BAD:
            self.skipped += bool(line.strip())

    def newest(self, key: tuple, ts: float) -> int | None:
        times = self.times.get(key, ())
        n = bisect_right(times, (ts, math.inf))
        return times[n - 1][1] if n else None

    def notice(self, line: str, ts: float, me: str):
        """Legacy notices resolve to each named sender's latest message before the prompt."""
        for part in line.split("; "):
            m = THREADS.search(part)
            threads = [int(t) for t in re.findall(r"\d+", m.group(1))] if m else []
            names = {w.lstrip("@") for w in re.findall(r"@?[\w.-]+", part)}
            keys = [(s,) for s in names if (s,) in self.times]
            if threads:
                keys = []
                for t in threads:
                    senders = self.threads.get(t, set())
                    relevant = senders if MORE.search(part) else names & senders or senders
                    keys.extend((t, s) for s in relevant)
            for key in keys:
                if key[-1] != me and (mid := self.newest(key, ts)) is not None:
                    yield mid


@dataclass(slots=True)
class _Step:
    ts: float
    seconds: float = 0.0
    event: dict | None = None
    output: int = 0


_Node = tuple[str, int]


def _ordered(lanes: dict[str, list[_Step]], edges: dict[_Node, set[_Node]], missing: set[_Node]):
    """Yield nodes and available cross-agent predecessors in deterministic Kahn order."""
    outgoing = defaultdict(list)
    indegree = {}
    for target, sources in edges.items():
        indegree[target] = len(sources) + bool(target[1])
        for source in sources:
            outgoing[source].append(target)
    next_step = dict.fromkeys(lanes, 0)

    def key(node: _Node) -> tuple[float, str, int]:
        name, i = node
        return lanes[name][i].ts, name, i

    ready = [key((name, 0)) for name, steps in lanes.items() if steps and not indegree.get((name, 0))]
    heapq.heapify(ready)
    remaining = sum(map(len, lanes.values()))
    while remaining:
        if ready:
            _, name, i = heapq.heappop(ready)
        else:
            # Conflicting causal evidence forms a cycle. Break cross-agent edges at the
            # earliest pending lane head, preserving all per-agent ordering.
            _, name, i = min(key((n, k)) for n, k in next_step.items() if k < len(lanes[n]))
            missing.add((name, i))
        node = name, i
        yield node, [source for source in edges.get(node, ()) if source[1] < next_step[source[0]]]
        next_step[name] = i + 1
        remaining -= 1
        successors = outgoing.get(node, [])
        if i + 1 < len(lanes[name]):
            successors.append((name, i + 1))
        for target in successors:
            target_name, k = target
            if k < next_step[target_name]:
                continue  # a cross-edge already broken to resolve a cycle
            indegree[target] = indegree.get(target, 1) - 1
            if not indegree[target]:
                heapq.heappush(ready, key(target))


def _topological(lanes: dict[str, list[_Step]], edges: dict[_Node, set[_Node]],
                 incomplete: set[str], missing: set[_Node]) -> tuple[dict[str, float], set[str]]:
    clocks: dict[str, list[float]] = {name: [] for name in lanes}
    tainted: dict[str, list[bool]] = {name: [] for name in lanes}
    for (name, i), sources in _ordered(lanes, edges, missing):
        value = clocks[name][-1] if i else 0.0
        bad = (tainted[name][-1] if i else name in incomplete) or (name, i) in missing
        for sender, k in sources:
            value = max(value, clocks[sender][k])
            bad = bad or tainted[sender][k]
        clocks[name].append(value + lanes[name][i].seconds)
        tainted[name].append(bad)
    return ({name: values[-1] if values else 0.0 for name, values in clocks.items()},
            {name for name, values in tainted.items() if values and values[-1]} | incomplete)


def _graph(summaries: Iterable[list[dict]], board: Board, prefill_rate: float, decode_rate: float,
           independent: bool):
    heads, lanes, outputs = {}, {}, {}
    selection = None
    for summary in summaries:
        head = summary[0]
        if head.get("format") != FORMAT:
            raise ValueError(f"unknown summary format {head.get('format')!s}, not {FORMAT}")
        name = head["agent"]
        if name == SELECTOR:
            if selection is not None:
                raise ValueError("duplicate selector replay stream")
            selection = summary
            continue
        steps: list[_Step] = []
        heads[name], lanes[name], outputs[name] = head, steps, 0
        if head.get("parent") and len(summary) > 1:
            steps.append(_Step(min(row["ts"] for row in summary[1:]) - 1e-6,
                               event={"type": "start", "parent": head["parent"]}))
        for row in summary[1:]:
            ts, kind = row["ts"], row["type"]
            if kind == "call":
                steps.append(_Step(ts, row["new"] / prefill_rate + row["out"] / decode_rate, output=row["out"]))
                outputs[name] += row["out"]
            elif kind == "tool":
                steps.append(_Step(ts, ts - row["start"]))
            else:
                steps.append(_Step(ts, event=row))
        # At identical wall times a prompt enters the context before its call.
        steps.sort(key=lambda step: (step.ts, (step.event or {}).get("type") != "prompt"))

    times = {name: [s.ts for s in steps] for name, steps in lanes.items()}
    posts, spawns, prompts, finals = {}, {}, defaultdict(list), defaultdict(dict)
    deliveries = []
    for name in sorted(lanes):
        for i, step in enumerate(lanes[name]):
            row = step.event or {}
            kind, node = row.get("type"), (name, i)
            if kind == "posted":
                for mid in row["ids"]:
                    sender = board.messages.get(mid)
                    if sender is None or sender[0] == name:
                        posts.setdefault(mid, node)
            elif kind == "spawned":
                spawns.setdefault((name, row["child"]), node)
            elif kind == "prompt":
                prompts[name].append(node)
                if not independent and (final := row.get("final")) and final["reason"] in FINAL_BARRIER_REASONS:
                    finals[final["id"]].setdefault(name, node)
            elif kind == "sent":
                deliveries.append((node, row["to"]))

    edges: dict[_Node, set[_Node]] = defaultdict(set)
    missing: set[_Node] = set()
    available_at: dict[tuple[_Node, _Node], float] = {}
    incomplete = {name for name, head in heads.items() if head.get("skipped")
                  or head.get("missing_sessions") or ("sources" in head and not head["sources"])
                  or (head.get("output_tokens") or 0) > 0 and outputs[name] == 0}

    def catch_up(target: _Node, sender: str, at: float, anchor: _Node | None = None,
                 *, board_time: float | None = None) -> None:
        if sender == target[0]:
            return
        if sender not in lanes:
            missing.add(target)
        elif anchor is not None:
            edges[target].add(anchor)
            available_at[anchor, target] = -math.inf
        elif n := bisect_right(times[sender], at):
            source = (sender, n - 1)
            edges[target].add(source)
            if board_time is not None:
                key = (source, target)
                available_at[key] = min(board_time, available_at.get(key, math.inf))
            else:
                available_at[source, target] = -math.inf
        elif sender in incomplete:
            missing.add(target)

    for name in sorted(lanes):
        for i, step in enumerate(lanes[name]):
            node, row = (name, i), step.event or {}
            kind = row.get("type")
            if kind == "start":
                parent = row["parent"]
                anchor = spawns.get((parent, name))
                if anchor is not None and times[parent][anchor[1]] > step.ts + 1e-6:
                    anchor = None  # the first child event predates the spawn receipt
                catch_up(node, parent, times[parent][anchor[1]] if anchor else step.ts, anchor)
                continue
            if kind == "prompt":
                ids = row.get("message_ids")
                if not ids:
                    notices = row.get("notices") or [row.get("notice") or ""]
                    ids = {mid for line in notices for mid in board.notice(line, step.ts, name)}
                refs = [(mid, None) for mid in ids]
                if not independent and (final := row.get("final")) and final["reason"] in FINAL_BARRIER_REASONS:
                    for peer in final["agents"]:
                        if peer == name:
                            continue
                        if peer in finals[final["id"]]:
                            _, boundary = finals[final["id"]][peer]
                            if boundary:
                                edges[node].add((peer, boundary - 1))
                            elif peer in incomplete:
                                missing.add(node)
                        else:
                            catch_up(node, peer, step.ts)
            elif kind == "seen":
                refs = [(mid, None) for mid in row.get("ids", ())]
                refs.extend(row.get("refs", ()))
            else:
                continue
            for mid, expected_sender in refs:
                anchor, message = posts.get(mid), board.messages.get(mid)
                if anchor is not None and expected_sender in (None, anchor[0]):
                    catch_up(node, anchor[0], step.ts, anchor)
                elif message is not None and expected_sender in (None, message[0]):
                    catch_up(node, *message, board_time=message[1])
                elif kind == "prompt" and row.get("message_ids") and mid not in board.untracked:
                    missing.add(node)

    prompt_times = {name: [times[name][i] for _, i in nodes] for name, nodes in prompts.items()}
    for (sender, i), target in deliveries:
        n = bisect_left(prompt_times.get(target, ()), times[sender][i])
        if n < len(prompts.get(target, ())):
            catch_up(prompts[target][n], sender, times[sender][i], (sender, i))

    return lanes, edges, available_at, incomplete, missing, outputs, selection


def derive(summaries: Iterable[list[dict]], board: Board | None = None,
           prefill_rate: float = PREFILL_RATE, decode_rate: float = DECODE_RATE, *,
           independent: bool = False) -> dict:
    """Replay the five rules over each agent's steps and their causal dependencies."""
    validate_rates(prefill_rate, decode_rate)
    lanes, edges, _, incomplete, missing, outputs, selection = _graph(
        summaries, board or Board(None), prefill_rate, decode_rate, independent)
    clock, incomplete = _topological(lanes, edges, incomplete, missing)
    if selection is not None:
        after = _selector_after(selection[0])
        if set(after) - clock.keys():
            raise ValueError("selector replay is missing worker dependencies")
        calls = _selector_calls(selection)
        seconds = sum(row["new"] / prefill_rate + row["out"] / decode_rate for row in calls)
        clock[SELECTOR] = max(clock[name] for name in after) + seconds
        outputs[SELECTOR] = sum(row["out"] for row in calls)
    critical = max(sorted(clock), key=clock.get, default=None)
    return {"latency_s": round(clock[critical], 3) if critical else None,
            "critical_agent": critical,
            "agents": {n: round(c, 3) for n, c in sorted(clock.items())},
            "call_output_tokens": dict(sorted(outputs.items())), "incomplete_agents": sorted(incomplete),
            "prefill_rate": prefill_rate, "decode_rate": decode_rate}


def summarize_at(timestamps: Iterable[float], summaries: Iterable[list[dict]], board: Board | None = None,
                 prefill_rate: float = PREFILL_RATE, decode_rate: float = DECODE_RATE, *,
                 independent: bool = False) -> list[dict]:
    """Replay one graph at sorted inclusive Unix-second cutoffs.

    Calls and tools enter the clock when recorded as finished. An edge enters when both
    endpoints and any supporting board message are visible. A late edge can extend a path
    through steps already replayed (for example, when workers' clocks disagree).
    """
    validate_rates(prefill_rate, decode_rate)
    cutoffs = list(timestamps)
    if not all(math.isfinite(t) for t in cutoffs) or any(a > b for a, b in pairwise(cutoffs)):
        raise ValueError("snapshot timestamps must be finite and sorted")
    if not cutoffs:
        return []
    lanes, edges, available_at, _, missing, _, selection = _graph(
        summaries, board or Board(None), prefill_rate, decode_rate, independent)
    if selection is not None:
        after = _selector_after(selection[0])
        if set(after) - lanes.keys():
            raise ValueError("selector replay is missing worker dependencies")
        calls = sorted(_selector_calls(selection), key=lambda row: row["ts"])
        dependencies = {(name, len(lanes[name]) - 1) for name in after if lanes[name]}
        start = calls[0]["ts"] if calls else selection[0].get("ts", math.inf)
        lanes[SELECTOR] = [_Step(start)] + [
            _Step(row["ts"], row["new"] / prefill_rate + row["out"] / decode_rate, output=row["out"])
            for row in calls]
        edges[SELECTOR, 0] = dependencies

    # Reuse the order, including cycle breaks. Recompute clocks so a newly visible
    # edge can extend the receiver's entire suffix even when its clock ran ahead.
    ordered = list(_ordered(lanes, edges, missing))
    prefixes = []
    for cutoff in cutoffs:
        clocks, output = {}, 0
        for node, sources in ordered:
            name, i = node
            step = lanes[name][i]
            if step.ts > cutoff:
                continue
            value = clocks.get((name, i - 1), 0.0)
            for source in sources:
                if available_at.get((source, node), -math.inf) <= cutoff:
                    value = max(value, clocks.get(source, 0.0))
            clocks[node] = value + step.seconds
            output += step.output
        longest = max(clocks.values(), default=0.0 if lanes else None)
        prefixes.append({"derived_lat_s": round(longest, 3) if longest is not None else None,
                         "prefix_output_tokens": output})
    return prefixes


def straggler(latencies: list[float], n: int) -> float:
    """Expected maximum of n uniformly sampled latencies, without replacement."""
    m = len(latencies)
    if type(n) is not int or not 1 <= n <= m:
        raise ValueError('straggler requires 1 <= n <= m')
    return sum(value * (math.comb(i - 1, n - 1) / math.comb(m, n))
               for i, value in enumerate(sorted(latencies), 1) if i >= n)


def validate_rates(prefill_rate: float, decode_rate: float) -> None:
    """Reject invalid replay rates before reading or downloading evidence."""
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0
               for v in (prefill_rate, decode_rate)):
        raise ValueError('the prefill and decode rates must be finite and positive')


def recorded_rates(meta: dict) -> dict:
    """Rates for stored clocks. Older records without either field used the defaults."""
    if "prefill_rate" not in meta and "decode_rate" not in meta:
        return {"prefill_rate": PREFILL_RATE, "decode_rate": DECODE_RATE}
    rates = {key: meta.get(key) for key in ("prefill_rate", "decode_rate")}
    validate_rates(**rates)
    return rates


def worker_names(meta: dict, summaries: list[list[dict]]) -> set[str]:
    """Workers named by replay evidence, including workers without a Trial or a session."""
    return ({s[0]["agent"] for s in summaries} | set(meta.get("agents") or {})
            | set(meta.get("missing_sessions") or ())) - {SELECTOR}


def _has_output(rows) -> bool:
    return any(row.get("type") == "call" and _valid_tokens(out := row.get("out")) and out > 0 for row in rows)


def complete_agent_clocks(meta: dict, summaries: list[list[dict]],
                          output: dict[str, int | None] | None = None, *,
                          communicating: bool = False, partial_cohort: bool = False) -> set[str]:
    """The clocks whose sessions and known causal dependencies were available."""
    skipped = meta.get("skipped") or {}
    if meta.get("error") or not isinstance(skipped, dict) or skipped.get("board.jsonl"):
        return set()
    if communicating and not meta.get("board"):
        return set()
    missing = set(meta.get("missing_sessions") or ()) | set(meta.get("incomplete_agents") or ())
    clocks = meta.get("agents") or {}
    complete = set()
    for head, *calls in summaries:
        name, seconds = head.get("agent"), clocks.get(head.get("agent"))
        if (name in missing or skipped.get(name) or not head.get("sources") or head.get("skipped") or head.get("missing_sessions")
                or not _valid_tokens(seconds)):
            continue
        expected = (output or {}).get(name) or head.get("output_tokens") or 0
        if expected > 0 and not _has_output(calls):
            continue
        complete.add(name)
    if communicating and "incomplete_agents" not in meta and (
            partial_cohort or meta.get("missing_sessions") or skipped.keys() - {SELECTOR}
            or worker_names(meta, summaries) - complete):
        return set()
    return complete


def incremental_prefill(prompt: float, previous_prompt: float) -> float:
    """Replay Rule 1, charging the full prompt when the context shrinks."""
    return prompt if prompt < previous_prompt else prompt - previous_prompt


def selector_call_latency(usage: list[dict], prefill_rate: float = PREFILL_RATE,
                          decode_rate: float = DECODE_RATE) -> float | None:
    """Replay selector calls from their prompt and completion token counts."""
    validate_rates(prefill_rate, decode_rate)
    total = 0.0
    previous_prompt = 0
    for call in usage:
        prompt, completion = call.get('prompt_tokens'), call.get('completion_tokens')
        if not all(_valid_tokens(v) for v in (prompt, completion)):
            return None
        total += incremental_prefill(prompt, previous_prompt) / prefill_rate + completion / decode_rate
        previous_prompt = prompt
    return total


def read_summaries(path: Path) -> list[list[dict]]:
    """Read the concatenated replay streams from a latency.jsonl file."""
    summaries = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            if row.get("format") == FORMAT:
                summaries.append([row])
                continue
            if summaries and "format" not in row:
                summaries[-1].append(row)
                continue
        raise ValueError(f"{path}: malformed latency record")
    return summaries


def _valid_tokens(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _selector_after(header: dict) -> list[str]:
    after = header.get("after")
    if (not isinstance(after, list) or not after or any(not isinstance(n, str) or not n for n in after)
            or len(after) != len(set(after))):
        raise ValueError("selector replay requires a list of unique worker dependencies")
    return after


def _selector_calls(summary: list[dict]) -> list[dict]:
    calls = [row for row in summary[1:] if row.get("type") == "call"]
    if any(not _valid_tokens(row.get(field)) for row in calls for field in ("new", "out")):
        raise ValueError("selector replay contains invalid call tokens")
    return calls


def read_selector(path: Path) -> list[dict]:
    streams = read_summaries(path)
    if len(streams) != 1 or streams[0][0].get("agent") != SELECTOR:
        raise ValueError(f"{path}: expected one controller selector stream")
    summary = streams[0]
    after = _selector_after(summary[0])
    _selector_calls(summary)
    winner = summary[0].get("selected")
    if winner is not None and (not isinstance(winner, dict) or winner.get("agent") not in after
                               or not isinstance(winner.get("trial"), str) or not winner["trial"]):
        raise ValueError(f"{path}: invalid selector choice")
    return summary


def replay_evidence(meta: dict, summaries: list[list[dict]], agents: set[str],
                    *, selector_configured: bool = False, missing_agents: bool = False,
                    output: dict[str, int | None] | None = None, output_tokens: int | None = None) -> dict:
    """Index fields shared by local-run and exported evidence."""
    selection = next((s for s in summaries if s[0].get("agent") == SELECTOR), [])
    head = selection[0] if selection else {}
    workers = [r for stream in summaries if stream[0].get("agent") != SELECTOR for r in stream]
    reported = output_tokens if output_tokens is not None else sum(v or 0 for v in (output or {}).values())
    worker_complete, new = validate_summary(meta, workers, agents, output_tokens=reported)
    worker_complete = worker_complete and not missing_agents
    complete_clocks = complete_agent_clocks(meta, summaries, output)
    if meta.get("agents") is not None:
        worker_complete = worker_complete and agents <= complete_clocks
    configured = selector_configured or bool(selection)
    complete = worker_complete and not configured
    calls = [r for r in selection[1:] if r.get("type") == "call"]
    if worker_complete and calls and not head.get("skipped"):
        complete, new = validate_summary(meta, [*workers, *selection], agents, output_tokens=reported)

    def usage(field: str) -> int | None:
        values = [call.get(field) for call in calls]
        return sum(values) if values and not head.get("skipped") and all(type(v) is int and v >= 0 for v in values) else None

    return {"latency_complete": complete, "worker_latency_complete": worker_complete,
            "new_prefill": new if complete else None, "selector_configured": configured,
            "selection": head.get("selected"), "selector_called": bool(head.get("sources")),
            "selector_input_tokens": usage("prompt_tokens"),
            "selector_output_tokens": usage("out")}


def validate_summary(meta: dict, lines: list[dict], agents: set[str], *,
                     output_tokens: int | None = None) -> tuple[bool, int | None]:
    """Return completeness and new-prefill tokens for a replay summary."""
    if (not isinstance(meta, dict) or not isinstance(lines, list) or not lines
            or not all(isinstance(line, dict) for line in lines)
            or lines[0].get('format') != FORMAT
            or any('format' in line and line['format'] != FORMAT for line in lines)):
        return False, None
    value = meta.get('latency_s')
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return False, None
    headers = [line for line in lines if line.get('format') == FORMAT]
    selectors = [h for h in headers if h.get('agent') == SELECTOR]
    # A selector follows a parallel cohort's join or a team's last step (board-linked clocks).
    if selectors and (len(selectors) != 1
                      or (meta.get('independent') is not True and meta.get('board') is not True)
                      or selectors[0].get('after') != sorted(agents)):
        return False, None
    names = [h.get('agent') for h in headers if h.get('agent') != SELECTOR]
    if not agents or any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        return False, None
    parents = {h['agent']: h.get('parent') for h in headers}
    known = set(names)
    # Extra replayed agents must descend from an agent represented by a Trial.
    reachable = set(agents) & known
    while True:
        extended = reachable | {name for name, parent in parents.items() if isinstance(parent, str) and parent in reachable}
        if extended == reachable:
            break
        reachable = extended
    complete = bool(agents <= known and known == reachable
                    and (len(known) == 1 or meta.get('board') is True or meta.get('independent') is True)
                    and all(h.get('sources') and not h.get('skipped') and not h.get('missing_sessions') for h in headers)
                    and not any(meta.get(k) for k in ('missing_sessions', 'error', 'incomplete_agents')))
    skipped = meta.get('skipped') or {}
    complete = complete and isinstance(skipped, dict) and not any(n != SELECTOR or selectors for n in skipped)
    calls = [line for line in lines if line.get('type') == 'call']
    if (output_tokens or 0) > 0 and not _has_output(calls):
        complete = False
    counts = [line.get('new') for line in calls]
    new = sum(counts) if complete and counts and all(type(v) is int and v >= 0 for v in counts) else None
    return complete, new

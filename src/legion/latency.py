"""Derived latency of a run: the agents' raw harness sessions replayed under the five rules of
Avalon-M1, Appendix C.2. The rules, what each harness records and the summary format
(`legion-latency/1`) are in docs/export.md, "Derived latency".

Two passes, so a run of many large sessions fits in memory:
- pass 1 (`summarize`), per agent: stream its session files and keep only a summary, never
  their text. The worker records it after every burst (`Recorder`, reading only new lines), and
  `summarize` uses that record while it still matches the sessions. `summarize_all` runs agents
  in a process pool.
- pass 2 (`derive`): index the board once, merge the summaries in wall-clock order, and apply
  the rules at the given rates.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import math
import multiprocessing
import os
import re
from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from legion.controller.loop import NOTICE_HEAD
from legion.redact import safe_file

FORMAT = "legion-latency/1"
SELECTOR = "_selector"
RECORD = "latency.jsonl"  # the summary the worker records in the agent's harness home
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
# harnesses whose sessions pass 1 replays; Antigravity's are SQLite files, not JSON lines, so its
# agents count as missing sessions (the run's latency is then a lower bound)
REPLAYED = ("pi", "codex", "claude-code")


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
            if u and info.get("total_token_usage") != self.totals.get(path):  # repeats: one call
                self.totals[path] = info.get("total_token_usage")
                self.calls.append((ts, _int(u.get("input_tokens")), _int(u.get("output_tokens")),
                                   False, path))
        elif e.get("type") == "compacted" or kind == "context_compacted":
            self.calls.append((ts, 0, 0, True, path))  # no usage recorded for the summary call
        elif e.get("type") != "response_item":
            return
        elif kind in ("function_call", "custom_tool_call", "local_shell_call"):
            args = p.get("arguments") or p.get("input") or p.get("action")
            self.called[path, p.get("call_id")] = (ts, self.kind(p.get("name"), args))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            start, tool = self.called.pop((path, p.get("call_id")), (ts, None))
            self.tool(start, ts, tool, _text(p.get("output")))
        elif kind == "message" and p.get("role") == "user":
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
            self.merged[key] = (max(ts, old[0]), prompt,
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
            if not (prompt or full):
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
        records += [{"type": "tool", "ts": end, "start": start} for start, end in blocks]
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
    if (summary := recorded(sessions.parent, glob)) is not None:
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
        if summary[0]["format"] == FORMAT and summary[0]["sources"] == sizes:
            return summary
    except (*BAD, OSError):
        pass
    return None


def parent_of(events: Path) -> str | None:
    """The spawning agent, from legion's event log (`session_started`)."""
    with events.open(encoding="utf-8", errors="replace") as f:
        return next((e["data"]["parent"] for e in entries(f)
                     if isinstance(e.get("data"), dict) and e["data"].get("parent")), None)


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


def _newest(hits) -> list[tuple[str, float]]:
    """One catch-up per sender, to its newest message: a clock never goes back, so older ones
    from the same sender cannot raise it."""
    return list(dict(sorted(hits, key=lambda h: h[1])).items())


class _Items:
    """One agent's replay steps as flat arrays: wall time, seconds to add or the send time to
    catch up with, the sender (an index into derive's names; -1: seconds to add) and the order
    the steps were made in, which breaks ties."""

    __slots__ = ("order", "sender", "ts", "value")

    def __init__(self) -> None:
        self.ts, self.value, self.sender, self.order = array("d"), array("d"), array("i"), array("q")

    def add(self, ts: float, value: float, sender: int, order: int) -> None:
        self.ts.append(ts)
        self.value.append(value)
        self.sender.append(sender)
        self.order.append(order)

    def sort(self) -> None:
        """By wall time, seconds before catch-ups, then the order made."""
        keys = sorted(range(len(self.ts)), key=lambda k: (self.ts[k], self.sender[k] >= 0,
                                                          self.order[k]))
        for name in self.__slots__:
            column = getattr(self, name)
            setattr(self, name, array(column.typecode, (column[k] for k in keys)))

    def steps(self, name: str):
        for k in range(len(self.ts)):
            yield self.ts[k], self.sender[k] >= 0, self.order[k], name, k


def derive(summaries: Iterable[list[dict]], board: Board | None = None,
           prefill_rate: float = PREFILL_RATE, decode_rate: float = DECODE_RATE) -> dict:
    """Pass 2: merge the summaries in wall-clock order under the five rules. Returns the
    latency, each agent's clock and the critical agent. `summaries` may be a generator: each
    summary is reduced to flat arrays (`_Items`) as it comes and not kept."""
    validate_rates(prefill_rate, decode_rate)
    board = board or Board(None)
    heads, prompts, first, items = {}, {}, {}, {}
    names: dict[str, int] = {}  # every sender a step refers to -> its index
    spawns, sends = [], []  # resolved once every agent's header and prompts are known
    order = 0
    selection = None
    for summary in summaries:
        if summary[0].get("format") != FORMAT:
            raise ValueError(f"unknown summary format {summary[0].get('format')!s}, not {FORMAT}")
        me = summary[0]["agent"]
        if me == SELECTOR:
            if selection is not None:
                raise ValueError("duplicate selector replay stream")
            selection = summary
            continue
        heads[me], own = summary[0], items.setdefault(me, _Items())
        prompts[me] = array("d", (r["ts"] for r in summary[1:] if r["type"] == "prompt"))
        if len(summary) > 1:
            first[me] = summary[1]["ts"]
        for r in summary[1:]:
            ts, kind, hits = r["ts"], r["type"], ()
            if kind == "call":
                own.add(ts, r["new"] / prefill_rate + r["out"] / decode_rate, -1, order)
                order += 1
            elif kind == "tool":
                own.add(ts, ts - r["start"], -1, order)
                order += 1
            elif kind == "prompt" and r.get("notice"):
                hits = board.notice(r["notice"], ts, me)
            elif kind == "seen":
                found = [board.messages.get(i) for i in r["ids"]]
                found += [m for i, who in r["refs"] if (m := board.messages.get(i)) and m[0] == who]
                hits = (m for m in found if m and m[0] != me)
            elif kind == "spawned":
                spawns.append((me, r["child"], ts))
            elif kind == "sent":
                sends.append((me, ts, r["to"], order))
                order += 1
            for who, at in _newest(hits):
                own.add(ts, at, names.setdefault(who, len(names)), order)
                order += 1
    spawned = {}  # child -> spawn time, from its parent's spawn result
    for parent, child, ts in spawns:
        if heads.get(child, {}).get("parent") == parent:
            spawned.setdefault(child, ts)
    for me, ts, to, made in sends:  # it arrives as the target's next prompt
        if (times := prompts.get(to)) is not None and (n := bisect_left(times, ts)) < len(times):
            items[to].add(times[n], ts, names.setdefault(me, len(names)), made)
    for child, head in heads.items():
        start = spawned.get(child, math.inf)
        if child in first:  # no spawn result, or one after the child began: its first event
            start = min(start, first[child] - 1e-6)
        if head.get("parent") in heads and start < math.inf:
            items[child].add(start, start, names.setdefault(head["parent"], len(names)), order)
            order += 1
    for steps in items.values():
        steps.sort()
    senders = list(names)
    clock = dict.fromkeys(heads, 0.0)
    walls = {n: array("d") for n in heads}
    clocks = {n: array("d") for n in heads}
    for ts, catch_up, _, name, k in heapq.merge(*(s.steps(n) for n, s in items.items())):
        steps = items[name]
        if catch_up:
            sender = senders[steps.sender[k]]
            n = bisect_right(walls.get(sender, ()), steps.value[k])
            clock[name] = max(clock[name], clocks[sender][n - 1] if n else 0.0)
        else:
            clock[name] += steps.value[k]
        walls[name].append(ts)
        clocks[name].append(clock[name])
    if selection is not None:
        after = _selector_after(selection[0])
        if set(after) - clock.keys():
            raise ValueError("selector replay is missing worker dependencies")
        seconds = sum(row["new"] / prefill_rate + row["out"] / decode_rate
                      for row in _selector_calls(selection))
        clock[SELECTOR] = max(clock[name] for name in after) + seconds
    critical = max(clock, key=clock.get, default=None)
    return {"latency_s": round(clock[critical], 3) if critical else None,
            "critical_agent": critical,
            "agents": {n: round(c, 3) for n, c in sorted(clock.items())},
            "prefill_rate": prefill_rate, "decode_rate": decode_rate}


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
                    *, selector_configured: bool = False, missing_agents: bool = False) -> dict:
    """Index fields shared by local-run and exported evidence."""
    selection = next((s for s in summaries if s[0].get("agent") == SELECTOR), [])
    head = selection[0] if selection else {}
    workers = [r for stream in summaries if stream[0].get("agent") != SELECTOR for r in stream]
    worker_complete, new = validate_summary(meta, workers, agents)
    worker_complete = worker_complete and not missing_agents
    configured = selector_configured or bool(selection)
    complete = worker_complete and not configured
    calls = [r for r in selection[1:] if r.get("type") == "call"]
    if worker_complete and calls and not head.get("skipped"):
        complete, new = validate_summary(meta, [*workers, *selection], agents)

    def usage(field: str) -> int | None:
        values = [call.get(field) for call in calls]
        return sum(values) if values and not head.get("skipped") and all(type(v) is int and v >= 0 for v in values) else None

    return {"latency_complete": complete, "worker_latency_complete": worker_complete,
            "new_prefill": new if complete else None, "selector_configured": configured,
            "selection": head.get("selected"), "selector_called": bool(head.get("sources")),
            "selector_input_tokens": usage("prompt_tokens"),
            "selector_output_tokens": usage("out")}


def validate_summary(meta: dict, lines: list[dict], agents: set[str]) -> tuple[bool, int | None]:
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
    if selectors and (len(selectors) != 1 or meta.get('independent') is not True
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
                    and all(h.get('sources') and not h.get('skipped') for h in headers)
                    and not any(meta.get(k) for k in ('missing_sessions', 'skipped', 'error')))
    calls = [line for line in lines if line.get('type') == 'call']
    counts = [line.get('new') for line in calls]
    new = sum(counts) if complete and counts and all(type(v) is int and v >= 0 for v in counts) else None
    return complete, new

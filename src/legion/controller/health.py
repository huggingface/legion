"""Controller health (docs/health.md): world and provider probes, per-swarm snapshots, token
usage per hour and hourly per-agent rollups for the run viewer.

Every SAMPLE_S the controller probes each swarm's world (`GET /manifest` timed, `GET /metrics`
when the manifest lists `metrics-v1`, the Slurm job state when `world.slurm_job_name` is set)
and the inference blocks with `metrics: true` (vLLM Prometheus text), then builds one snapshot per
swarm from the store (heartbeats, telemetry), the swarm stream and in-memory counters fed by
`post_events`. Agent event files are never read; the swarm stream is tailed by byte offset.
The 30 s snapshots stay in memory (6 h); every 10th one, slimmed, is stored (48 h) and
appended to `metrics/<swarm>/<YYYY-MM-DD>T<HH>.jsonl` (one file per 6 hours).

For the run viewer it also writes `rollups/<swarm>/<YYYY-MM-DDTHH>.jsonl`: one line per agent
active that hour, the whole file rewritten with the running totals every 5 min, when the hour
closes and at shutdown (hours by arrival time at the controller; a restart within an hour
reloads the file and keeps adding to it). And `run.json` at the state root (at start, on each
new generation, at the end).

And `states/<swarm>/<YYYY-MM-DDTHH>.jsonl`: the same sampled seconds per agent in 5-min buckets,
the hour's file rewritten whole with the rollups; `states/<swarm>/latest.json` every sample.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from legion.controller.reconcile import HOLD_WARN_AFTER, agent_state, swarm_stream
from legion.controller.store import Row, Store
from legion.models import Event, SwarmSpec, hit_max_turns, world_tools
from legion.world.host import world_token
from legion.world.protocol import TOKEN_HEADER

log = logging.getLogger("legion.health")

SAMPLE_S = 30.0  # LEGION_HEALTH_INTERVAL overrides
PROBE_TIMEOUT_S = 5.0
KEEP_30S = 6 * 3600.0  # in memory only
ROLLUP_S = 300.0  # every 10th sample is stored (slim) and the open hour's rollups rewritten
KEEP_5M = 48 * 3600.0
STUCK_KEPT = 20  # stuck agents per type in a stored (slim) sample
STUCK_S = 30 * 60.0  # working with no event for longer: listed as stuck (LEGION_STUCK_MIN)
NEAR_LIMIT_S = 3600.0  # alert: a worker reaches its memory limit within this
TOOL_ALERT_PCT = 20.0  # alert: a tool's error or refusal share over the last sample
RECENT_EVENTS = 10
NOISY = ("loop_tick", "loop_wake")  # swarm-stream events that are not control-plane actions
TOKEN_FIELDS = (("input", "input"), ("output", "output"), ("cache_read", "cacheRead"),
                ("cache_write", "cacheWrite"), ("reasoning", "reasoning"))
DOWN_AFTER = 2  # consecutive failed manifest probes before `world_down`
DOWN_PAUSE_S = 1800.0  # world down this long: pause the types that use it (LEGION_WORLD_DOWN_PAUSE_S)
VLLM_METRICS = {"num_requests_waiting": "waiting", "num_requests_running": "running",
                "gpu_cache_usage_perc": "kv", "kv_cache_usage_perc": "kv",
                "request_success_total": "completed"}  # vLLM v0 / v1 names
VLLM_KEEP_S = 120.0  # per-server samples kept for the ramp's hold_if (reconcile.vllm_busy)


_PROM = re.compile(r"^([A-Za-z_:][\w:]*)(\{[^}]*\})?\s+(\S+)")


def parse_vllm(text: str) -> dict[str, float]:
    """`waiting`, `running`, `completed` (summed over label sets; aborted requests are not
    completed) and `kv` (max) from vLLM's /metrics."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _PROM.match(line)
        key = VLLM_METRICS.get(m.group(1).rsplit(":", 1)[-1]) if m else None
        if key is None or (key == "completed" and 'finished_reason="abort"' in (m.group(2) or "")):
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        out[key] = max(out.get(key, 0.0), v) if key == "kv" else out.get(key, 0.0) + v
    return out


def hour_of(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H")


def _tokens(u: Mapping[str, Any]) -> dict[str, int]:
    """TokenUsage fields from a TokenUsage dump or a pi `usage` object (camelCase)."""
    return {k: int(u.get(k) or u.get(alt) or 0) for k, alt in TOKEN_FIELDS}


def _add(acc: dict[str, int], d: Mapping[str, int]) -> None:
    for k, v in d.items():
        acc[k] = acc.get(k, 0) + v


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json(path: Path, doc: Any) -> None:
    _write_text(path, json.dumps(doc, sort_keys=True) + "\n")


def slim(body: dict[str, Any]) -> dict[str, Any]:
    """A snapshot body for storage: worker aggregates instead of the per-worker map, at most
    STUCK_KEPT stuck agents per type (`stuck_n` has the count)."""
    ws = list(body["workers"].values())
    fracs = [w["mem"]["nonreclaim_mb"] / w["mem"]["limit_mb"] for w in ws
             if w["mem"].get("nonreclaim_mb") is not None and w["mem"].get("limit_mb")]
    etas = [w["eta_limit_s"] for w in ws if w.get("eta_limit_s") is not None]
    workers = {"count": len(ws), "max_nonreclaim_frac": round(max(fracs), 3) if fracs else None,
               "min_eta_limit_s": min(etas) if etas else None,
               "restoring": sum(1 for w in ws if w.get("restore")),
               "relaunches": sum(w.get("relaunches", 0) for w in ws)}
    types = {t: {**ty, "stuck": ty["stuck"][:STUCK_KEPT], "stuck_n": len(ty["stuck"])}
             for t, ty in body["types"].items()}
    return {**body, "workers": workers, "types": types}


class Health:
    def __init__(self, store: Store, *, token: str = "", secrets: Mapping[str, str] = os.environ,
                 jobs: Any = None, transport: httpx.AsyncBaseTransport | None = None,
                 run: str | None = None) -> None:
        self.store, self.token, self.secrets, self.jobs = store, token, secrets, jobs
        self.run_name = run or store.data_dir.resolve().name
        self.transport = transport
        self.world: dict[str, dict[str, Any]] = {}  # swarm -> {up, manifest_ms, slurm_state, metrics}
        self.providers: dict[str, dict[str, dict[str, float]]] = {}  # swarm -> provider -> summed queue
        self.servers: dict[str, dict[str, dict[str, dict]]] = {}  # swarm -> provider -> server -> probe
        self._server_fails: dict[str, int] = {}  # server root -> consecutive failed scrapes
        self._fails: dict[str, int] = {}  # swarm -> consecutive failed manifest probes
        self._first_fail: dict[str, float] = {}
        self.down_since: dict[str, float] = {}  # swarm -> first failed probe of the outage
        self.down_pause_s = float(secrets.get("LEGION_WORLD_DOWN_PAUSE_S", DOWN_PAUSE_S))
        self.loops: Any = None  # the LoopEngine (pause / resume), set by create_app
        self.stuck_s = float(secrets.get("LEGION_STUCK_MIN", STUCK_S / 60)) * 60
        self._lock = threading.Lock()  # post_events (request threads) vs tick (a thread)
        self._tick_lock = threading.Lock()
        self._closed_sampler = False
        self._last_tick = 0.0
        self._since: float | None = None  # first tick: "no event since" baseline after a restart
        self._last_event: dict[str, float] = {}  # agent -> when its last event arrived
        self._open: dict[str, dict[str, dict[str, int]]] = {}  # agent -> model -> message usage
        self._usage: dict[tuple[str, str, str], dict[str, int]] = {}  # (swarm, hour, type) -> new
        self._offset: dict[str, int] = {}  # swarm stream bytes read
        self.samples: dict[str, deque] = {}  # swarm -> the 30 s samples {ts, body}, 6 h
        self._relaunches: dict[str, Counter] = {}  # swarm -> worker id -> crash/planned_restart
        self._recent: dict[str, deque] = {}  # swarm -> last control-plane events
        self._tools: dict[str, dict[str, dict]] = {}  # swarm -> worker -> counters, last tick
        self._prev_tick: dict[str, float] = {}
        self._last_5m: dict[str, float] = {}
        self._hour: str | None = None  # the open rollup hour
        self._rollups: dict[str, dict[str, Any]] = {}  # agent -> its line for the open hour
        self._closed: list[dict[str, dict[str, Any]]] = []  # closed hours not yet written
        self._rollups_at = 0.0  # when the open hour's files were last written
        self._run_gens: dict[str, int] | None = None  # generations run.json was written for
        self._buckets: dict[str, dict[tuple[str, str, str], dict]] = {}  # hour -> (swarm, b, agent) -> line

    # ------------------------------------------------------------------ counters (post_events)
    def on_events(self, a: Row, evs: list[Event], now: float) -> None:
        """Token usage by type and hour from `turn_ended` / `turn_interrupted` totals, with
        assistant `message` usage counted only for turns that never got one (cut by a worker
        death) or whose total is empty: a turn's message usage is held until its turn_ended /
        turn_interrupted (then dropped: a non-empty turn total wins) or until the next
        turn_started / session_* event (then counted)."""
        with self._lock:
            self._last_event[a["name"]] = now
            for ev in evs:
                self._count(a, ev, now)

    def _count(self, a: Row, ev: Event, now: float) -> None:
        name, d = a["name"], ev.data
        r = self._rollup(a, now)
        r["events"][ev.type] = r["events"].get(ev.type, 0) + 1
        ts = ev.ts.isoformat()
        r["first_ts"] = r["first_ts"] or ts
        r["last_ts"] = ts
        if ev.type == "message":
            m = d.get("message") or {}
            if m.get("role") == "assistant" and isinstance(m.get("usage"), dict):
                held = self._open.setdefault(name, {}).setdefault(m.get("model") or "unknown", {})
                _add(held, _tokens(m["usage"]))
            elif m.get("role") == "toolResult":
                t = r["tools"].setdefault(m.get("toolName") or "?", {"n": 0, "err": 0})
                t["n"] += 1
                t["err"] += bool(m.get("isError"))
        elif ev.type == "error":
            r["errors"] += 1
        elif ev.type in ("turn_ended", "turn_interrupted"):
            p = d.get("data") or {}
            if ev.type == "turn_ended":
                r["turns"] += 1
                r["tool_calls"] += int(p.get("tool_calls") or 0)
                why = f"{p.get('reason') or ''} {p.get('subtype') or ''}"
                out = ("max_turns" if hit_max_turns(p) else "max_budget" if "budget" in why
                       else "error" if p.get("error") or p.get("status") not in (None, "completed")
                       else "done")
                r["out"][out] += 1
            held = self._open.pop(name, {})
            tokens = {m: _tokens(u) for m, u in (p.get("tokens") or {}).items()}
            if not any(any(u.values()) for u in tokens.values()):
                tokens = held  # no usage in the turn total (usage_missing): what messages had
            for model, u in tokens.items():
                self._spend(a, model, u, now)
        elif ev.type == "turn_started" or ev.type.startswith("session_"):
            for model, u in self._open.pop(name, {}).items():
                self._spend(a, model, u, now)

    def _spend(self, a: Row, model: str, u: dict[str, int], now: float) -> None:
        _add(self._usage.setdefault((a["swarm"], hour_of(now), a["type"]), {}), u)
        _add(self._rollup(a, now)["tokens"].setdefault(model, {}), u)

    # ------------------------------------------------------------------ hourly rollups
    def _roll(self, now: float) -> None:
        """Close the open hour when `now` is past it (under the lock)."""
        h = hour_of(now)
        if h != self._hour:
            if self._rollups:
                self._closed.append(self._rollups)
            self._hour, self._rollups = h, {}
            # a restart within the hour: go on from the lines written before it
            for path in (self.store.data_dir / "rollups").glob(f"*/{h}.jsonl"):
                try:
                    for line in path.read_text(encoding="utf-8").splitlines():
                        r = json.loads(line)
                        r.pop("ephemeral", None)
                        self._rollups[r["agent"]] = {**r, "swarm": path.parent.name}
                except (OSError, ValueError, KeyError):
                    log.exception("cannot reload %s", path)

    def _rollup(self, a: Row, now: float) -> dict[str, Any]:
        self._roll(now)
        r = self._rollups.get(a["name"])
        if r is None:
            r = self._rollups[a["name"]] = {
                "h": self._hour, "agent": a["name"], "swarm": a["swarm"], "type": a["type"],
                "parent": a.get("parent"), "turns": 0,
                "out": {"done": 0, "max_turns": 0, "max_budget": 0, "error": 0},
                "working_s": 0.0, "pending_s": 0.0, "idle_s": 0.0, "tool_calls": 0, "tools": {},
                "tokens": {}, "events": {}, "wakes": 0, "errors": 0, "first_ts": None,
                "last_ts": None}
        return r

    def _write_hour(self, rollups: dict[str, dict[str, Any]]) -> None:
        """Write one hour's files whole: one line per active agent (replace, never append)."""
        specs = {sw["name"]: sw["spec"] for sw in self.store.list_swarms()}
        files: dict[Path, list[str]] = {}
        for r in rollups.values():
            if not (r["events"] or r["working_s"] or r["pending_s"]):
                continue  # idle all hour, nothing happened: not active
            r = dict(r)
            swarm = r.pop("swarm")
            ts = specs[swarm].types.get(r["type"]) if swarm in specs else None
            r["ephemeral"] = bool(ts and ts.ephemeral)
            path = self.store.data_dir / "rollups" / swarm / f"{r['h']}.jsonl"
            files.setdefault(path, []).append(json.dumps(r, sort_keys=True))
        for path, out in files.items():
            _write_text(path, "\n".join(sorted(out)) + "\n")

    def _write_open_hour(self, now: float) -> None:
        with self._lock:
            self._roll(now)
            current = json.loads(json.dumps(self._rollups))  # a copy, taken under the lock
        self._write_hour(current)
        self._write_buckets(now)
        self._rollups_at = now

    # ------------------------------------------------------------------ 5-min state buckets
    def _bucket_hour(self, h: str) -> dict[tuple[str, str, str], dict]:
        """The hour's bucket lines; a restart within the hour reloads its files (under the lock)."""
        lines = self._buckets.get(h)
        if lines is None:
            lines = self._buckets[h] = {}
            for path in (self.store.data_dir / "states").glob(f"*/{h}.jsonl"):
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    log.exception("cannot reload %s", path)
                    continue
                for line in text.splitlines():
                    try:
                        r = json.loads(line)
                        lines[(path.parent.name, r["b"], r["agent"])] = r
                    except (ValueError, KeyError, TypeError):
                        log.warning("skipping a bad line in %s", path)
        return lines

    def _write_buckets(self, now: float) -> None:
        """Rewrite each hour's `states/<swarm>/<hour>.jsonl` whole; closed hours are then
        dropped and never written again."""
        with self._lock:
            hours = {h: [(k, dict(r)) for k, r in lines.items()]
                     for h, lines in self._buckets.items()}
        for h, lines in hours.items():
            files: dict[str, list[str]] = {}
            for (swarm, _, _), r in lines:
                files.setdefault(swarm, []).append(json.dumps(r))
            for swarm, out in files.items():
                _write_text(self.store.data_dir / "states" / swarm / f"{h}.jsonl",
                            "\n".join(sorted(out)) + "\n")
            if h != hour_of(now):
                with self._lock:
                    self._buckets.pop(h, None)

    def _sample_states(self, swarm: str, agents: list[Row], states: dict[str, str],
                       pending: dict[str, int], dt: float, now: float) -> None:
        """Working / pending / idle seconds, sampled: each tick adds its interval to the state
        each agent is in (pending: idle with a prompt queued)."""
        pieces, t = [], now - dt  # the interval split at the 5-min bucket boundaries
        while t < now:
            end = min(now, (t // 300 + 1) * 300)
            d = datetime.fromtimestamp(t, UTC)
            pieces.append((f"{d:%Y-%m-%dT%H}:{d.minute // 5 * 5:02d}", end - t))
            t = end
        with self._lock:
            for a in agents:
                st = states[a["name"]]
                key = ("working_s" if st == "working" else
                       "pending_s" if pending.get(a["name"]) else "idle_s" if st == "idle"
                       else None)
                if key:
                    r = self._rollup(a, now)
                    r[key] = round(r[key] + dt, 1)
                short = key[0] if key else "s" if st == "stuck" else None
                for b, sec in pieces if short else ():  # zero fields are left out
                    line = self._bucket_hour(b[:13]).setdefault(
                        (swarm, b, a["name"]), {"b": b, "agent": a["name"], "type": a["type"]})
                    line[short] = round(line.get(short, 0) + sec, 1)

    # ------------------------------------------------------------------ run.json
    def write_run(self, now: float, ended: bool = False) -> None:
        """`run.json` at the state root, for the run viewer (viewer layout, schema 1)."""
        swarms = self.store.list_swarms()
        path = self.store.data_dir / "run.json"
        if not swarms and not path.exists():
            return  # nothing applied yet
        try:
            started = json.loads(path.read_text())["started_at"]
        except (OSError, ValueError, KeyError):
            started = datetime.fromtimestamp(now, UTC).isoformat()
        spec: SwarmSpec | None = swarms[0]["spec"] if swarms else None
        _write_json(path, {
            "schema": 1, "run": self.run_name, "swarm": spec.swarm if spec else None,
            "swarms": [sw["name"] for sw in swarms], "started_at": started,
            "ended_at": datetime.fromtimestamp(now, UTC).isoformat() if ended else None,
            "status": "ended" if ended else "running", "states": True,
            "generation": swarms[0]["generation"] if swarms else None,
            "types": {t: {"harness": ts.harness.value, "model": ts.model, "replicas": ts.replicas}
                      for t, ts in spec.types.items()} if spec else {}})
        self._run_gens = {sw["name"]: sw["generation"] for sw in swarms}

    def close(self, now: float) -> None:
        """At shutdown: a last snapshot, the open hour's rollups, run.json as ended."""
        with self._tick_lock:
            self._closed_sampler = True
            now = max(now, self._last_tick)
            self._tick(now)
            self._write_open_hour(now)
            self.write_run(now, ended=True)

    # ------------------------------------------------------------------ snapshots
    def tick(self, now: float) -> None:
        """One snapshot per swarm: kept in memory (30 s, 6 h) and as metrics/<swarm>/latest.json;
        every 5 min also stored slim (48 h) and appended to metrics/<swarm>/<date>T<HH>.jsonl,
        and the open hour's rollups rewritten."""
        with self._tick_lock:
            if not self._closed_sampler:
                self._tick(now)

    def _tick(self, now: float) -> None:
        self._last_tick = now
        with self._lock:
            if self._since is None:
                self._since = now
            self._roll(now)
            usage, self._usage = self._usage, {}
            closed, self._closed = self._closed, []
        try:
            while usage:
                key = next(iter(usage))
                self.store.add_usage(*key, usage[key])
                del usage[key]
            while closed:
                self._write_hour(closed[0])
                closed.pop(0)
        except Exception:  # put back what was not written: the next tick retries it
            with self._lock:
                for key, u in usage.items():
                    _add(self._usage.setdefault(key, {}), u)
                self._closed[:0] = closed
            raise
        if now - self._rollups_at >= ROLLUP_S - 1:
            self._write_open_hour(now)
        swarms = self.store.list_swarms()
        if self._run_gens != {sw["name"]: sw["generation"] for sw in swarms}:
            self.write_run(now)
        for sw in swarms:
            spec: SwarmSpec = sw["spec"]
            self._tail(spec.swarm, now)
            body = self.snapshot(spec, now)
            sample = {"ts": now, "body": body}
            with self._lock:
                self.samples.setdefault(spec.swarm, deque(maxlen=int(KEEP_30S / SAMPLE_S))
                                        ).append(sample)
            _write_json(self.store.data_dir / "metrics" / spec.swarm / "latest.json", sample)
            if now - self._last_5m.get(spec.swarm, 0.0) >= ROLLUP_S - 1:
                self._last_5m[spec.swarm] = now
                small = slim(body)
                self.store.add_health_sample(spec.swarm, now, "5m", small, KEEP_5M)
                d = datetime.fromtimestamp(now, UTC)
                # 6-hour files: each state push re-uploads a changed file whole, keep them small
                name = f"{d:%Y-%m-%d}T{d.hour // 6 * 6:02d}.jsonl"
                path = self.store.data_dir / "metrics" / spec.swarm / name
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": now, "body": small}, sort_keys=True) + "\n")

    def latest(self, swarm: str) -> dict[str, Any] | None:
        """The newest 30 s sample, else (after a restart) the newest stored slim one, marked
        `before_restart`: this controller has not taken one yet."""
        with self._lock:
            mem = self.samples.get(swarm)
            if mem:
                return mem[-1]
        rows = self.store.health_samples(swarm, "5m", limit=1)
        return {**rows[0], "before_restart": True} if rows else None

    def history(self, swarm: str, since: float) -> list[dict[str, Any]]:
        with self._lock:
            return [x for x in self.samples.get(swarm, ()) if x["ts"] >= since]

    def _tail(self, swarm: str, now: float) -> None:
        """New swarm-stream events: relaunch counts and the recent control-plane actions."""
        key = swarm_stream(swarm)
        relaunches = self._relaunches.setdefault(swarm, Counter())
        recent = self._recent.setdefault(swarm, deque(maxlen=RECENT_EVENTS))
        off = self._offset.get(swarm)
        live = off is not None  # the first read is history: no wakes counted from it
        path = self.store._events_path(swarm, key)
        if not path.exists():
            self._offset[swarm] = 0
            return
        off = 0 if off is None or path.stat().st_size < off else off  # shorter: a new file
        with path.open("rb") as f:
            f.seek(off)
            data = f.read()
        end = data.rfind(b"\n") + 1  # whole lines only
        self._offset[swarm] = off + end
        for raw in data[:end].splitlines():
            e = json.loads(raw)
            data_ = e.get("data") or {}
            if live and e["type"] == "loop_wake" and (a := self.store.get_agent(e["agent"])):
                with self._lock:
                    self._rollup(a, now)["wakes"] += 1
            if e["type"] in ("crash", "planned_restart"):
                relaunches[data_.get("target")] += 1
            if e["type"] not in NOISY:
                with self._lock:
                    recent.append({"ts": e["ts"], "type": e["type"], "data": data_})

    def recent_events(self, swarm: str) -> list[dict]:
        with self._lock:
            return list(self._recent.get(swarm, ()))

    def snapshot(self, spec: SwarmSpec, now: float) -> dict[str, Any]:
        swarm = spec.swarm
        workers = {w["id"]: w for w in self.store.list_workers(swarm)}
        relaunches = self._relaunches.get(swarm, Counter())
        out_workers: dict[str, Any] = {}
        tools: dict[str, dict[str, float]] = {}
        last, seen = self._tools.get(swarm, {}), {}
        prev_tick = self._prev_tick.get(swarm)
        self._prev_tick[swarm] = now
        for wid, w in workers.items():
            tel = json.loads(w.get("telemetry") or "{}")
            mem = tel.get("mem") or {}
            restore = tel.get("restore")
            if restore:
                restore = {**restore, "eta_s": _restore_eta(restore, now)}
            out_workers[wid] = {"hb": w["last_heartbeat"], "mem": mem, "slope_mb_h": mem.get("slope_mb_h"),
                                "eta_limit_s": mem.get("eta_limit_s"), "restore": restore,
                                "relaunches": relaunches.get(wid, 0)}
            cur, prev = tel.get("tools") or {}, last.get(wid)
            seen[wid] = cur
            for name, c in cur.items():
                t = tools.setdefault(name, {"n": 0, "err": 0, "refused": 0, "max_s": 0.0})
                t["max_s"] = max(t["max_s"], c.get("max_s") or 0.0)
                if prev is None:
                    continue  # first sight of this worker: no interval to rate over
                p = prev.get(name) or {}
                if c.get("n", 0) < p.get("n", 0):
                    p = {}  # a new worker process: its counters restarted
                for k in ("n", "err", "refused"):
                    t[k] += max(0, c.get(k, 0) - p.get(k, 0))
        self._tools[swarm] = seen  # workers gone since are dropped
        minutes = (now - prev_tick) / 60 if prev_tick and now > prev_tick else None
        out_tools = {name: {
            "rate_per_min": round(t["n"] / minutes, 2) if minutes else None,
            "err_pct": round(100 * t["err"] / t["n"], 1) if t["n"] else None,
            "refused_pct": round(100 * t["refused"] / t["n"], 1) if t["n"] else None,
            "max_s": t["max_s"]} for name, t in tools.items()}

        types: dict[str, Any] = {}
        baseline = self._since or now
        agents = self.store.list_agents(swarm)
        lv = spec.compute.liveness()
        states = {a["name"]: agent_state(a, workers.get(a["worker"]), now, lv).value
                  for a in agents}
        pending = self.store.pending_counts(swarm)
        if prev_tick and now > prev_tick:
            self._sample_states(swarm, agents, states, pending, min(now - prev_tick, 2 * SAMPLE_S),
                                now)
        _write_json(self.store.data_dir / "states" / swarm / "latest.json", {"ts": now, "states": {
            n: "pending" if st == "idle" and pending.get(n) else st for n, st in states.items()}})
        pinned: dict[str, list[str]] = {}  # server host:port -> agents pinned to it
        for a in agents:
            if a.get("endpoint"):
                pinned.setdefault(a["endpoint"], []).append(a["name"])
            t = types.setdefault(a["type"], {"by_state": Counter(), "stuck": [], "gens": Counter()})
            state = states[a["name"]]
            t["by_state"][state] += 1
            t["gens"][a.get("rev") or "unknown"] += 1
            silent = now - self._last_event.get(a["name"], baseline)
            if state == "stuck" or (state == "working" and silent > self.stuck_s):
                t["stuck"].append({"agent": a["name"], "state": state, "silent_s": round(silent)})
        for t in types.values():
            t["by_state"], t["gens"] = dict(t["by_state"]), dict(t["gens"])
            t["stuck"].sort(key=lambda x: -x["silent_s"])

        hour = hour_of(now)
        by_type = {r["type"]: {k: r.get(k, 0) for k, _ in TOKEN_FIELDS}
                   for r in self.store.usage(swarm, hour)}
        servers = {p: {host: {**sv, "agents": len(pinned.get(host, ())),
                              **({"dead_agents": sorted(pinned.get(host, ()))[:STUCK_KEPT]}
                                 if sv["dead"] else {})}
                       for host, sv in hosts.items()}
                   for p, hosts in self.servers.get(swarm, {}).items()}
        body = {"world": self.world.get(swarm), "workers": out_workers, "types": types,
                "tools": out_tools, "providers": self.providers.get(swarm, {}),
                "provider_servers": servers, "ramps": self._ramps(spec),
                "tokens": {"hour": hour, "by_type": by_type}}
        body["alerts"] = alerts(body)
        return body

    def _ramps(self, spec: SwarmSpec) -> dict[str, dict[str, Any]]:
        """Per ramp type (`ramp:<type>`, reconcile._ramp): step k of n, the next step's size and
        time (epoch s; None while held, released or at the end) and the consecutive holds."""
        out = {}
        for name, ts in spec.types.items():
            r = ts.replicas_ramp
            st = self.store.get_control(spec.swarm, f"ramp:{name}") if r else None
            if st is None:
                continue
            steps, k = r.schedule(), st["step"]
            nxt = steps[k + 1] if k + 1 < len(steps) else None
            out[name] = {"step": k, "steps": len(steps) - 1, "replicas": ts.replicas, "max": r.max,
                         "next_add": nxt[1] - steps[k][1] if nxt and k >= 0 else None,
                         "next_at": st["t0"] + nxt[0] if nxt and "paused_at" not in st else None,
                         "holds": st.get("holds", 0)}
        return out

    async def run(self, interval: float = SAMPLE_S) -> None:
        """Probe, then snapshot, every `interval` s, until cancelled."""
        while True:
            now = time.time()
            try:
                await self.probe(now)
            except Exception:
                log.exception("health probe failed")
            try:
                await asyncio.to_thread(self.tick, now)
            except Exception:
                log.exception("health snapshot failed")
            await asyncio.sleep(interval)

    # ------------------------------------------------------------------ probes
    async def probe(self, now: float) -> None:
        async with httpx.AsyncClient(transport=self.transport, timeout=PROBE_TIMEOUT_S) as http:
            for sw in self.store.list_swarms():
                spec: SwarmSpec = sw["spec"]
                try:
                    await self._probe_world(http, spec, now)
                    await self._probe_providers(http, spec)
                except Exception:  # a probe never stops the loop
                    log.exception("health probe of %s failed", spec.swarm)

    async def _probe_world(self, http: httpx.AsyncClient, spec: SwarmSpec, now: float) -> None:
        w = spec.world
        if w is None or not w.endpoint:
            self.world.pop(spec.swarm, None)
            return
        token = world_token(spec, self.token, self.secrets)
        headers = {TOKEN_HEADER: token} if token else {}
        state: dict[str, Any] = {"up": False, "manifest_ms": None, "slurm_state": None,
                                 "metrics": None, "ts": now}
        t0 = time.monotonic()
        error = None
        try:
            r = await http.get(f"{w.endpoint}/manifest", headers=headers)
            state["manifest_ms"] = round((time.monotonic() - t0) * 1000, 1)
            state["up"] = r.status_code == 200
            if not state["up"]:
                error = f"manifest answered {r.status_code}"
            elif "metrics-v1" in (r.json().get("capabilities") or []):
                m = await http.get(f"{w.endpoint}/metrics", headers=headers)
                if m.status_code == 200:
                    state["metrics"] = m.json()  # stored as-is
        except (httpx.HTTPError, ValueError) as e:
            error = f"{type(e).__name__}: {e}"[:200]
        if w.slurm_job_name and hasattr(self.jobs, "state_by_name"):
            try:
                st = await asyncio.to_thread(self.jobs.state_by_name, w.slurm_job_name)
                state["slurm_state"] = st or "absent"
            except Exception as e:  # noqa: BLE001 - squeue missing, failing or timing out
                log.warning("squeue for world %s: %s: %s", w.slurm_job_name, type(e).__name__, e)
                state["slurm_state"] = "unknown"
        self.world[spec.swarm] = state
        fails = 0 if state["up"] else self._fails.get(spec.swarm, 0) + 1
        prev, self._fails[spec.swarm] = self._fails.get(spec.swarm, 0), fails
        state["fails"] = fails  # alerts: down only after DOWN_AFTER in a row
        if fails == 1:
            self._first_fail[spec.swarm] = now
        if fails == DOWN_AFTER:
            self.down_since[spec.swarm] = self._first_fail.get(spec.swarm, now)
            self._event(spec.swarm, now, "world_down", {
                "endpoint": w.endpoint, "error": error, "slurm_state": state["slurm_state"]})
        elif fails == 0 and prev >= DOWN_AFTER:
            self.down_since.pop(spec.swarm, None)
            self._event(spec.swarm, now, "world_up", {
                "endpoint": w.endpoint, "manifest_ms": state["manifest_ms"]})
        await asyncio.to_thread(self._world_holds, spec, now, state["up"])  # the loop lock: off the event loop

    def _world_holds(self, spec: SwarmSpec, now: float, up: bool = False) -> None:
        """Down for `world.down_pause_s` (default LEGION_WORLD_DOWN_PAUSE_S, 1800 s; 0 never):
        hold every type with world tools (`auto`, reason world_down). Up: lift the automatic
        holds only (also those left by a controller restart); operator holds stay."""
        if self.loops is None or spec.world is None:
            return
        since = self.down_since.get(spec.swarm)
        held = (self.store.swarm_flags(spec.swarm).get("holds") or {}).get("types", {})
        if since is None:
            if up and any(h.get("auto") and h.get("reason") == "world_down"
                          for h in held.values()):
                self.loops.resume(spec.swarm, by="controller", auto_only=True,
                                  reason="world_down")
            return
        limit = spec.world.down_pause_s
        limit = self.down_pause_s if limit is None else limit
        if limit and now - since >= limit:
            types = [t for t, ts in spec.types.items() if world_tools(ts, spec.world)]
            if types and not set(types) <= set(held):
                self.loops.pause(spec.swarm, types=types, reason="world_down", by="controller",
                                 auto=True)

    async def _probe_providers(self, http: httpx.AsyncClient, spec: SwarmSpec) -> None:
        """Summed queues per provider (`providers`, the run viewer reads it) and per server
        (`provider_servers`, `host:port`): up, or down with the error and the consecutive
        failed scrapes (`dead` from DOWN_AFTER on), and its queues; and per server the last 2
        minutes of `[ts, waiting, running, completed]` in the store (`vllm`) for the ramp's
        hold_if; a failed or incomplete scrape empties that server's samples (the ramp then
        holds)."""
        out: dict[str, dict[str, float]] = {}
        per: dict[str, dict[str, dict[str, Any]]] = {}
        old = self.store.get_control(spec.swarm, "vllm") or {}
        servers: dict[str, list[list[float]]] = {}
        now = time.time()
        for name, p in spec.inference_blocks().items():
            if not p.metrics:
                continue
            q, hosts = out.setdefault(name, {}), per.setdefault(name, {})
            for base in p.endpoints:
                root = base.rstrip("/").removesuffix("/v1")
                servers[root] = []
                try:
                    r = await http.get(f"{root}/metrics")
                    r.raise_for_status()
                except httpx.HTTPError as e:
                    n = self._server_fails[root] = self._server_fails.get(root, 0) + 1
                    hosts[urlsplit(root).netloc] = {"up": False, "fails": n, "dead": n >= DOWN_AFTER,
                                                    "error": f"{type(e).__name__}: {e}"[:200]}
                    continue
                self._server_fails[root] = 0
                m = parse_vllm(r.text)
                hosts[urlsplit(root).netloc] = {"up": True, "fails": 0, "dead": False, **m}
                for k, v in m.items():
                    q[k] = max(q.get(k, 0.0), v) if k == "kv" else q.get(k, 0.0) + v
                if "waiting" in m and "running" in m:
                    servers[root] = [x for x in old.get(root, []) if now - x[0] <= VLLM_KEEP_S] + [
                        [now, m["waiting"], m["running"], m.get("completed", 0.0)]]
        self.providers[spec.swarm], self.servers[spec.swarm] = out, per
        if servers or old:
            self.store.put_control(spec.swarm, "vllm", servers)

    def _event(self, swarm: str, now: float, kind: str, data: dict[str, Any]) -> None:
        log.warning("%s: %s %s", swarm, kind, data)
        self.store.append_events(swarm, swarm_stream(swarm), [Event(
            type=kind, ts=datetime.fromtimestamp(now, UTC), agent="", data=data)])


def _restore_eta(r: dict[str, Any], now: float) -> float | None:
    """Seconds left at the rate so far: remaining files / (files done / time since started)."""
    done, total, started = r.get("files_done") or 0, r.get("files_total") or 0, r.get("started")
    if not done or not started or total <= done:
        return None
    elapsed = now - datetime.fromisoformat(started).timestamp()
    return round((total - done) * elapsed / done) if elapsed > 0 else None


def alerts(body: dict[str, Any]) -> list[dict[str, str]]:
    """What needs a look, from one snapshot body."""
    out = []
    w = body.get("world")
    if w and not w["up"] and w.get("fails", DOWN_AFTER) >= DOWN_AFTER:  # one miss is no outage
        slurm = w.get("slurm_state")
        if slurm == "PENDING":  # queued for a node, e.g. at launch: not failing
            out.append({"kind": "world_pending", "msg": "world does not answer (Slurm job "
                        "PENDING: waiting for a node, not a crash)"})
        else:
            why = f" (Slurm job {slurm})" if slurm else ""
            out.append({"kind": "world_down", "msg": f"world does not answer{why}"})
    for wid, wk in body["workers"].items():
        eta = wk.get("eta_limit_s")
        if eta is not None and eta < NEAR_LIMIT_S:
            out.append({"kind": "memory", "msg": f"{wid} reaches its memory limit in "
                        f"{eta / 60:.0f} min"})
    for p, servers in (body.get("provider_servers") or {}).items():
        dead = {h: sv for h, sv in servers.items() if sv["dead"] and sv.get("agents")}
        if dead and all(sv["dead"] for sv in servers.values()):
            out.append({"kind": "provider_down", "msg": f"provider {p}: every server down "
                        f"({sum(sv['agents'] for sv in dead.values())} agents pinned)"})
        else:
            out += [{"kind": "dead_server", "msg": f"provider {p}: server {h} down, {sv['agents']} "
                     f"agents pinned to it ({', '.join(sv['dead_agents'][:5])}"
                     f"{', ...' if sv['agents'] > 5 else ''})"} for h, sv in dead.items()]
    for t, r in (body.get("ramps") or {}).items():
        if r["holds"] >= HOLD_WARN_AFTER:
            out.append({"kind": "ramp_held", "msg": f"ramp {t}: {r['holds']} consecutive capacity "
                        f"holds, replicas remain {r['replicas']}"})
    stuck = sum(len(t["stuck"]) for t in body["types"].values())
    if stuck:
        out.append({"kind": "stuck", "msg": f"{stuck} agents stuck or silent"})
    for name, t in body["tools"].items():
        for k in ("err_pct", "refused_pct"):
            if (t.get(k) or 0) >= TOOL_ALERT_PCT:
                out.append({"kind": "tool", "msg": f"{name}: {k.removesuffix('_pct')} {t[k]}%"})
    return out

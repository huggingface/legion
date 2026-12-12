"""Controller state in a bucket, for deployments whose disk does not survive a restart (job mode,
docs/deploy-job.md). Layout under the state URL (`hf://buckets/<ns>/<bucket>/controller/<group>`):

    state.db             SQLite snapshot (online backup API: consistent while the app writes)
    events/<swarm>/<agent>.jsonl   per-agent event streams, mirrored after the snapshot

`push` takes the snapshot first and mirrors the event files second, so a restored event file is
never shorter than the restored index by more than what the index never saw; `Store.repair_events`
trims the rest after a restore. A push is skipped when the store has not changed since the last
one. Anything written after the last push is lost on a hard kill: the loss window is the sync
interval (60 s by default), and a SIGTERM triggers a final push.

Event files are append-only, so the bucket keeps what was uploaded of each one: a periodic push
re-uploads a changed file whole, but the final push (SIGTERM, a short deadline) uploads only the
bytes appended since, as `events/<swarm>/<agent>.jsonl.tail/<offset>`. `restore` appends those
tails to their file (in offset order, stopping at a gap), and the next periodic push uploads the
whole file again and deletes them. After a restore the restored files count as uploaded, so the
first push after a restart is incremental too.

Health files (docs/health.md) are mirrored too: `metrics/<swarm>/latest.json` and the 6-hour
`<date>T<HH>.jsonl`, `rollups/<swarm>/<hour>.jsonl`, `states/<swarm>/`, and `run.json`, each uploaded whole when it
changed (also when the DB did not), and restored with the snapshot so a restarted controller
keeps adding to them.

A snapshot with no swarms is never restored: once the last swarm is removed, the next push
writes an empty snapshot, so a later controller in the same group starts clean.
`scripts/deploy-job.sh --down` also deletes the whole prefix (`clear`).
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import BinaryIO

from legion.controller.store import DB_NAME, Store
from legion.hub_retry import BucketBudget, bucket_budget
from legion.worker.sync import (
    BucketStore,
    copy_generation,
    generation_signature,
    staged_generation,
    upload_committed,
)

log = logging.getLogger("legion.state")

STATE_DB = "state.db"
EVENTS = "events"
DEFAULT_INTERVAL = 60.0
TAIL = ".tail"  # events/<swarm>/<agent>.jsonl.tail/<offset>: bytes appended after <offset>
MIRRORED = ("metrics", "rollups", "states", "run.json")  # health files, uploaded whole when changed
_CHECK = 4096  # bytes before the uploaded end that must still match for a tail upload


def _end_hash(source: BinaryIO, end: int) -> str:
    """Hash of the `_CHECK` bytes before `end` on the captured file descriptor."""
    start = max(0, end - _CHECK)
    source.seek(start)
    return hashlib.sha256(source.read(end - start)).hexdigest()


def _tail_name(offset: int) -> str:
    return f"{offset:016d}"


def merge_tails(events_dir: Path) -> tuple[dict[str, list[str]], set[str]]:
    """Append every `<file>.tail/<offset>` part to its file, in offset order, and remove the
    parts locally. Returns the remote tail paths per file, and the files left behind the
    bucket by a gap (a missing part) that must be uploaded whole."""
    tails: dict[str, list[str]] = {}
    gaps: set[str] = set()
    if not events_dir.is_dir():
        return tails, gaps
    for tail_dir in sorted(p for p in events_dir.rglob("*" + TAIL) if p.is_dir()):
        base = tail_dir.with_name(tail_dir.name[: -len(TAIL)])
        rel = f"{EVENTS}/{base.relative_to(events_dir).as_posix()}"
        parts = sorted((p for p in tail_dir.iterdir() if p.is_file() and p.name.isdigit()),
                       key=lambda p: int(p.name))
        tails[rel] = [f"{rel}{TAIL}/{p.name}" for p in parts]
        size = base.stat().st_size if base.exists() else 0
        with base.open("ab") as out:
            for part in parts:
                offset, data = int(part.name), part.read_bytes()
                if offset > size:
                    gaps.add(rel)
                    break
                if offset + len(data) > size:
                    out.write(data[size - offset:])
                    size = offset + len(data)
        for part in tail_dir.iterdir():
            part.unlink()
        tail_dir.rmdir()
    return tails, gaps


class StateSync:
    def __init__(self, bucket: BucketStore, data_dir: str | Path, *, events: bool = True) -> None:
        self.bucket = bucket
        self.data_dir = Path(data_dir)
        self.events = events
        self._pushed_at_change: int | None = None  # store.changes() at the last push
        self._lock = threading.Lock()  # the periodic push and the final push never overlap
        self._stopping = threading.Event()
        self.pushes = 0
        # What the bucket holds of each event file: (bytes, mtime_ns, _end_hash at those bytes).
        # None until the first push (or a restore) establishes it.
        self._uploaded: dict[str, tuple[int, int, str]] | None = None
        self._remote_tails: dict[str, list[str]] = {}  # tail parts in the bucket, per file
        self._obsolete_tails: set[str] = set()
        self._mirrored: dict[str, tuple[int, int, int, int, int]] = {}  # captured health generation
        self._restored = False

    def restore(self) -> bool:
        """Before the Store opens: replace the local DB (and event files) with the bucket's copy.
        Returns False when the bucket has no snapshot, or one without swarms (the last swarm
        was removed): the controller then starts empty."""
        if STATE_DB not in self.bucket.list(STATE_DB):
            log.info("state: no snapshot in the bucket; starting empty")
            return False
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.data_dir / (STATE_DB + ".restore")
        self.bucket.download([(STATE_DB, tmp)])
        summary = snapshot_summary(tmp)
        if not summary["swarms"]:
            tmp.unlink(missing_ok=True)
            log.info("state: the bucket snapshot has no swarms (all removed); starting empty")
            return False
        db = self.data_dir / DB_NAME
        for suffix in ("-wal", "-shm"):  # a stale WAL must not be replayed onto the snapshot
            Path(str(db) + suffix).unlink(missing_ok=True)
        os.replace(tmp, db)
        if self.events:
            events_dir = self.data_dir / EVENTS
            self.bucket.sync_down(EVENTS, events_dir)
            self._remote_tails, gaps = merge_tails(events_dir)
            # The restored files are what the bucket holds: the next push sends changes only.
            self._uploaded = {rel: rec for rel, (path, rec) in self._scan(events_dir).items()
                              if rel not in gaps}
        for name in MIRRORED:
            if name.endswith(".json"):
                if name in self.bucket.list(name):
                    self.bucket.download([(name, self.data_dir / name)])
            else:
                self.bucket.sync_down(name, self.data_dir / name)
        self._mirrored = dict(self._scan_mirrored())
        self._restored = True
        log.info("state: restored %d swarms (%s), %d agents, %d workers from the bucket",
                 len(summary["swarms"]), ", ".join(summary["swarms"]), summary["agents"],
                 summary["workers"])
        return True

    def clear(self) -> int:
        """Delete everything under the state prefix (`deploy-job.sh --down`). Returns the count."""
        files = self.bucket.list("")
        if files:
            self.bucket.delete(files)
        return len(files)

    def _scan_mirrored(self) -> list[tuple[str, tuple[int, int, int, int, int]]]:
        out = []
        for name in MIRRORED:
            root = self.data_dir / name
            for path in [root] if root.is_file() else root.rglob("*") if root.is_dir() else []:
                if path.is_file() and not path.name.endswith(".tmp"):
                    try:
                        st = path.stat()
                    except FileNotFoundError:
                        continue
                    out.append((path.relative_to(self.data_dir).as_posix(),
                                generation_signature(st)))
        return out

    @staticmethod
    def _scan(events_dir: Path) -> dict[str, tuple[Path, tuple[int, int, str]]]:
        out = {}
        for path in events_dir.rglob("*"):
            if path.is_file():
                with path.open("rb") as source:
                    st = os.fstat(source.fileno())
                    rel = f"{EVENTS}/{path.relative_to(events_dir).as_posix()}"
                    out[rel] = (path, (st.st_size, st.st_mtime_ns, _end_hash(source, st.st_size)))
        return out

    def periodic_budget(self) -> BucketBudget:
        return BucketBudget(stop=self._stopping)

    def stop_periodic(self) -> None:
        """Close periodic admission and interrupt its backoff or active Xet transfer."""
        self._stopping.set()

    def push(self, store: Store, *, force: bool = False, final: bool = False,
             budget: BucketBudget | None = None) -> int:
        """Publish an owned generation. The lock stays with the blocking publisher, including
        when its async waiter is cancelled. A later publisher must acquire it within its budget."""
        with bucket_budget(budget, stop=None if final else self._stopping) as limit:
            if not final and self._stopping.is_set():
                raise TimeoutError("state publisher stopped")
            if not self._lock.acquire(timeout=limit.remaining()):
                raise TimeoutError("waiting for the previous state publisher")
            try:
                limit.remaining()
                if not final and self._stopping.is_set():
                    raise TimeoutError("state publisher stopped")
                return self._push(store, force, final, limit)
            finally:
                self._lock.release()

    def _push(self, store: Store, force: bool, final: bool, budget: BucketBudget) -> int:
        if self.pushes == 0 and not self._restored and not store.list_swarms():
            return 0  # a fresh, empty controller never overwrites a checkpoint it did not restore
        changes = store.changes()
        commit_db = force or changes != self._pushed_at_change
        if not commit_db:
            return self._push_mirrors()
        with tempfile.TemporaryDirectory(prefix="legion-state-", dir=self.data_dir) as tmp:
            snap = Path(tmp) / STATE_DB
            event_root = Path(tmp) / EVENTS
            events_dir = self.data_dir / EVENTS
            with budget.transfer():
                store.backup_to(snap)
                events = (self._stage_events(events_dir, event_root, final)
                          if self.events and events_dir.is_dir() else None)
            budget.remaining()
            self.bucket.upload([(snap, STATE_DB)])
            files = 1
            if events is not None:
                files += self._publish_events(event_root, *events)
        self._pushed_at_change = changes
        self.pushes += 1

        # The DB and event generation have been acknowledged. An unsuccessful
        # mirror is retried on a later push, even if the DB stays unchanged.
        try:
            remaining = budget.remaining() - 0.1  # leave time to return the acknowledgement
            if remaining > 0:
                with bucket_budget(BucketBudget(min(5.0, remaining), stop=budget.stop, hard=True)):
                    files += self._push_mirrors()
        except Exception:
            log.warning("state: health mirror publication failed after checkpoint", exc_info=True)
        return files

    def _push_mirrors(self) -> int:
        changed = [(self.data_dir / rel, rel) for rel, rec in self._scan_mirrored()
                   if self._mirrored.get(rel) != rec]
        if not changed:
            return 0
        with staged_generation(changed, directory=self.data_dir, skip_missing=True, trim_jsonl=True) as (
            mirrors, captured
        ):
            if mirrors:
                self.bucket.upload(mirrors)
                self._mirrored.update({rel: captured[path] for path, rel in changed if path in captured})
            return len(mirrors)

    def _stage_events(self, events_dir: Path, target: Path, final: bool):
        whole, parts, records, tails = [], [], {}, {}
        target.mkdir()
        for path in events_dir.rglob("*"):
            if not path.is_file():
                continue
            rel = f"{EVENTS}/{path.relative_to(events_dir).as_posix()}"
            with path.open("rb") as source:
                st = os.fstat(source.fileno())
                old = (self._uploaded or {}).get(rel)
                if old is not None and (st.st_size, st.st_mtime_ns) == old[:2]:
                    continue
                offset = 0
                remote = rel
                if final and old and st.st_size > old[0] and _end_hash(source, old[0]) == old[2]:
                    offset = old[0]
                    remote = tails[rel] = f"{rel}{TAIL}/{_tail_name(offset)}"
                local = target.parent / remote
                copy_generation(source, st, local, offset=offset)
                records[rel] = (st.st_size, st.st_mtime_ns, _end_hash(source, st.st_size))
                (parts if rel in tails else whole).append((local, remote))
        return whole, parts, records, tails

    def _publish_events(self, event_root, whole, parts, records, tails) -> int:
        if self._uploaded is None:
            self.bucket.sync_up(event_root, EVENTS)  # also drops remote files missing here
            self._uploaded = records
            self._remote_tails = {}
            return len(records)
        rel_by_tail = {tail: rel for rel, tail in tails.items()}

        def record_parts(paths):
            for name in paths:
                rel = rel_by_tail[name]
                sent = self._remote_tails.setdefault(rel, [])
                if name not in sent:
                    sent.append(name)
                self._obsolete_tails.discard(name)
                self._uploaded[rel] = records[rel]

        def record_whole(paths):
            for rel in paths:
                self._obsolete_tails.update(self._remote_tails.pop(rel, ()))
                self._uploaded[rel] = records[rel]

        upload_committed(self.bucket, parts, record_parts)
        upload_committed(self.bucket, whole, record_whole)
        if self._obsolete_tails:
            self.bucket.delete(sorted(self._obsolete_tails))
            self._obsolete_tails.clear()
        return len(whole) + len(parts)


def snapshot_summary(path: str | Path) -> dict:
    """Swarm names and agent/worker counts of a snapshot file (read-only)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        swarms = [r[0] for r in db.execute("SELECT name FROM swarms ORDER BY name")]
        agents = db.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
        workers = db.execute("SELECT COUNT(*) FROM workers").fetchone()[0]
    finally:
        db.close()
    return {"swarms": swarms, "agents": agents, "workers": workers}


def state_sync_from_env(env, data_dir: str | Path) -> StateSync | None:
    """LEGION_STATE_URL (hf://buckets/<ns>/<bucket>/<prefix>) turns state sync on;
    LEGION_STATE_EVENTS=0 keeps event files local."""
    url = env.get("LEGION_STATE_URL")
    if not url:
        return None
    from legion.worker.sync import HubBucketStore

    bucket = HubBucketStore(url, token=env.get("HF_TOKEN") or None)
    return StateSync(bucket, data_dir, events=env.get("LEGION_STATE_EVENTS", "1") != "0")

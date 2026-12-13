"""Atomic repository snapshots on shared disk or in a Hub bucket.

Storage runs in a disposable spawned process: cancelling a deadline kills the client,
without leaving a thread holding a resource lock. A remote server may still finish a
request it already accepted; the bucket API has no compare-and-swap ownership fence.
"""

import asyncio
import logging
import multiprocessing
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from legion.hub_retry import _chain as exception_chain
from legion.hub_retry import retry
from legion.worker.sync import BucketStore, HubBucketStore

log = logging.getLogger(__name__)

STORAGE_TIMEOUT = 90.0


def _storage_call(pipe, path, bucket, hub, key, operation, filename, pending=None):
    """Spawn target. Construct Hub clients here rather than pickle their connection pools."""
    try:
        if hub is not None:
            bucket = HubBucketStore(hub[0], token=hub[1])
        store = RepoCheckpoint(path=path, bucket=bucket, key=key)
        result = (retry(lambda: store.load(filename)) if operation == "load"
                  else store.save(filename, pending=pending))
        pipe.send((True, result))
    except Exception as exc:
        # Send only the type and HTTP status; exception text/URLs may contain credentials.
        status = next((response.status_code for cause in exception_chain(exc)
                       if (response := getattr(cause, "response", None)) is not None
                       and isinstance(getattr(response, "status_code", None), int)), None)
        if status is None:  # Xet sometimes exposes the status only in a wrapped error string.
            status = next((int(match[1]) for cause in exception_chain(exc)
                           if (match := re.search(r"HTTP status (?:client|server) error \((\d{3})\b",
                                                  str(cause), re.IGNORECASE))), None)
        detail = type(exc).__name__ + (f", HTTP {status}" if status is not None else "")
        pipe.send((False, detail))
    finally:
        pipe.close()


class RepoCheckpoint:
    def __init__(self, *, path: Path | None = None, bucket: BucketStore | None = None,
                 key: str = "", identity: str | None = None):
        if (path is None) == (bucket is None):
            raise ValueError("choose a shared path or a bucket for the repository checkpoint")
        self.path, self.bucket, self.key, self.identity = path, bucket, key, identity
        self._writable = True
        self._process = None
        self._uploads = asyncio.Lock()
        self.generation = 0

    @property
    def location(self):
        if self.path is not None:
            return str(self.path)
        if isinstance(self.bucket, HubBucketStore):
            return f"hf://buckets/{self.bucket.bucket_id}/{self.bucket.base}{self.key}"
        return self.key

    @property
    def writable(self):
        return self._writable

    @writable.setter
    def writable(self, value):
        self._writable = value
        if not value and self._process is not None and self._process.is_alive():
            self._process.kill()

    async def transfer(self, operation: str, filename: Path, *, deadline: float):
        """Own staging in the parent so killing the storage child cannot strand its partial file."""
        if self.path is not None:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._sweep_staging()
            if operation == "save":
                with tempfile.TemporaryDirectory(dir=self.path.parent,
                                                 prefix=f".{self.path.name}.", suffix=".tmp") as tmp:
                    return await self._transfer(operation, filename, deadline=deadline,
                                                pending=Path(tmp) / "snapshot.tar")
        return await self._transfer(operation, filename, deadline=deadline)

    def _sweep_staging(self):
        cutoff = time.time() - 2 * STORAGE_TIMEOUT
        for pattern in (f".{self.path.name}.*.tmp", "tmp*.tmp"):
            for folder in self.path.parent.glob(pattern):
                try:
                    if (folder.is_dir() and not folder.is_symlink()
                            and folder.stat().st_mtime < cutoff):
                        shutil.rmtree(folder)
                except FileNotFoundError:
                    pass  # Another startup may already have swept this abandoned directory.
                except OSError as exc:
                    log.warning("Cannot remove stale local_repo staging %s: %s", folder, exc)

    async def _transfer(self, operation, filename, *, deadline, pending=None):
        """Bound storage and reap the child before releasing staging or publication locks."""
        if operation == "save" and not self.writable:
            raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
        context = multiprocessing.get_context("spawn")
        reader, writer = context.Pipe(duplex=False)
        hub, bucket = None, self.bucket
        if isinstance(bucket, HubBucketStore):
            hub = (f"hf://buckets/{bucket.bucket_id}/{bucket.base}", bucket.api.token)
            bucket = None
        process = context.Process(target=_storage_call,
                                  args=(writer, self.path, bucket, hub, self.key, operation, filename, pending),
                                  daemon=True)
        loop = asyncio.get_running_loop()
        exited = loop.create_future()
        try:
            process.start()
        except BaseException:
            reader.close()
            writer.close()
            process.close()
            raise
        writer.close()
        self._process = process

        def done():
            if not exited.done():
                exited.set_result(None)

        loop.add_reader(process.sentinel, done)
        try:
            async with asyncio.timeout_at(min(deadline, loop.time() + STORAGE_TIMEOUT)):
                await asyncio.shield(exited)
            if not reader.poll():
                raise RuntimeError("local_repo checkpoint storage process exited without a result")
            try:
                ok, result = reader.recv()
            except EOFError:
                raise RuntimeError("local_repo checkpoint storage client was stopped") from None
            if not ok:
                raise RuntimeError(f"local_repo checkpoint storage failed ({result})")
            return result
        finally:
            if process.is_alive():
                process.kill()
            # Shield the exit notification so cancellation cannot leave an upload running.
            try:
                await asyncio.wait_for(asyncio.shield(exited), 1)
            finally:
                loop.remove_reader(process.sentinel)
                await asyncio.to_thread(process.join, 1)
                reader.close()
                self._process = None
                if not process.is_alive():
                    process.close()

    async def publish(self, snapshot: Path, generation: int, *, deadline: float):
        """Order client uploads; an accepted server request may outlive client cancellation."""
        async with asyncio.timeout_at(deadline):
            async with self._uploads:
                if generation <= self.generation:
                    return
                await self.transfer("save", snapshot, deadline=deadline)
                self.generation = generation

    def load(self, destination: Path) -> bool:
        """False only when absent. An unreadable checkpoint must never cause a fresh seed."""
        if self.path is not None:
            if not self.path.exists():
                return False
            shutil.copyfile(self.path, destination)
        else:
            if self.key not in self.bucket.list(self.key):
                return False
            self.bucket.download([(self.key, destination)])
        return True

    def save(self, snapshot: Path, *, pending: Path | None = None) -> None:
        """Blocking backend operation, called by the bounded storage process."""
        if not self.writable:
            raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
        if self.path is None:
            self.bucket.upload([(snapshot, self.key)])
            return
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if pending is None:
            with tempfile.TemporaryDirectory(dir=self.path.parent, suffix=".tmp") as tmp:
                self._save_path(snapshot, Path(tmp) / "snapshot.tar")
        else:
            self._save_path(snapshot, pending)
        directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _save_path(self, snapshot, pending):
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out, snapshot.open("rb") as source:
            shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
        if not self.writable:
            raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
        os.replace(pending, self.path)

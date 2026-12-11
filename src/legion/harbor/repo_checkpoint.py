"""Atomic repository snapshots on shared disk or in a Hub bucket.

Storage runs in a disposable spawned process: cancelling a deadline kills the client,
without leaving a thread holding a resource lock. A remote server may still finish a
request it already accepted; the bucket API has no compare-and-swap ownership fence.
"""

import asyncio
import multiprocessing
import os
import shutil
import tempfile
import time
from pathlib import Path

from legion.worker.sync import BucketStore, HubBucketStore

STORAGE_TIMEOUT = 90.0


def _storage_call(pipe, path, bucket, hub, key, operation, filename):
    """Spawn target. Construct Hub clients here rather than pickle their connection pools."""
    try:
        if hub is not None:
            bucket = HubBucketStore(hub[0], token=hub[1])
        store = RepoCheckpoint(path=path, bucket=bucket, key=key)
        for attempt in range(3):
            try:
                result = getattr(store, operation)(filename)
                pipe.send((True, result))
                return
            except Exception:
                if operation != "load" or attempt == 2:
                    raise
                time.sleep(0.1 * (attempt + 1))
    except Exception as exc:
        # Transport exceptions can carry credentials/URLs. Keep them out of the IPC error.
        pipe.send((False, type(exc).__name__))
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
    def writable(self):
        return self._writable

    @writable.setter
    def writable(self, value):
        self._writable = value
        if not value and self._process is not None and self._process.is_alive():
            self._process.kill()

    async def transfer(self, operation: str, filename: Path, *, deadline: float):
        """Bound the entire storage operation, including waiting for the spawned client."""
        if operation == "save" and not self.writable:
            raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
        context = multiprocessing.get_context("spawn")
        reader, writer = context.Pipe(duplex=False)
        hub, bucket = None, self.bucket
        if isinstance(bucket, HubBucketStore):
            hub = (f"hf://buckets/{bucket.bucket_id}/{bucket.base}", bucket.api.token)
            bucket = None
        process = context.Process(target=_storage_call,
                                  args=(writer, self.path, bucket, hub, self.key, operation, filename),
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
                process.join(timeout=0)
                reader.close()
                self._process = None
                if not process.is_alive():
                    process.close()

    async def publish(self, snapshot: Path, generation: int, *, deadline: float):
        """Serial uploads with monotonic generations; an older cut never replaces a newer one."""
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

    def save(self, snapshot: Path) -> None:
        """Blocking backend operation, called by the bounded storage process."""
        if not self.writable:
            raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
        if self.path is None:
            self.bucket.upload([(snapshot, self.key)])
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent, suffix=".tmp") as tmp:
            pending = Path(tmp) / "snapshot.tar"
            with pending.open("wb") as out, snapshot.open("rb") as source:
                shutil.copyfileobj(source, out)
                out.flush()
                os.fsync(out.fileno())
            if not self.writable:
                raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
            os.replace(pending, self.path)
        directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

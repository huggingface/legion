"""A single atomic local-repo snapshot, on Slurm's shared disk or in a Hub bucket.

The archive contains Git data, never host configuration, hooks or gateway credentials.
The worker supplies this storage; it is not part of resources.local_repo's public options.
"""

import os
import shutil
import tempfile
from pathlib import Path

from legion.worker.sync import BucketStore


class RepoCheckpoint:
    def __init__(self, *, path: Path | None = None, bucket: BucketStore | None = None,
                 key: str = ""):
        if (path is None) == (bucket is None):
            raise ValueError("choose a shared path or a bucket for the repository checkpoint")
        self.path, self.bucket, self.key = path, bucket, key
        self.writable = True  # revoked when the controller declares this worker stale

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
        """Publish one complete object; a failed write keeps the previous snapshot intact."""
        if not self.writable:
            raise RuntimeError("local_repo checkpoint belongs to a replaced worker")
        if self.path is None:
            # batch_bucket_files replaces a file atomically; no delete-mirror or multipart
            # manifest whose entries could disagree after an interrupted upload.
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

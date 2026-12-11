"""Filesystem-backed fake Hub bucket for spawned checkpoint clients."""

import json
import os
import shutil
import time


class DiskBucket:
    """Fake bucket backed by files so real spawned storage clients share durable state."""

    def __init__(self, root):
        self.root = root
        (root / "files").mkdir(parents=True)

    @property
    def files(self):
        return {p.relative_to(self.root / "files").as_posix(): p.read_bytes()
                for p in (self.root / "files").rglob("*") if p.is_file()}

    @property
    def uploads(self):
        log = self.root / "uploads.jsonl"
        return [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []

    @property
    def unavailable(self):
        return (self.root / "unavailable").exists()

    @unavailable.setter
    def unavailable(self, value):
        if value:
            (self.root / "unavailable").touch()
        else:
            (self.root / "unavailable").unlink(missing_ok=True)

    def upload(self, files):
        (self.root / "started").write_text(str(os.getpid()))
        if self.unavailable:
            raise OSError("bucket unavailable")
        delay = self.root / "delay"
        if delay.exists():
            time.sleep(float(delay.read_text()))
        for source, key in files:
            path = self.root / "files" / key
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".tmp")
            shutil.copyfile(source, pending)
            pending.replace(path)
        with (self.root / "uploads.jsonl").open("a") as log:
            log.write(json.dumps([key for _, key in files]) + "\n")

    def list(self, prefix):
        failures = self.root / "load-failures"
        if failures.exists() and (count := int(failures.read_text())) > 0:
            failures.write_text(str(count - 1))
            raise OSError("transient listing failure")
        return [key for key in self.files if key.startswith(prefix)]

    def download(self, files):
        for key, destination in files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / "files" / key, destination)

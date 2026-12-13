"""Copy Git bundles without modifying packs or passing redaction over compressed bytes."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from legion.redact import Scrubber, max_bytes, open_regular

BUNDLE = "local_repo/repository.bundle"
TASK_MANIFEST = "local_repo/task.json"


def git(*args, **kwargs) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_NO_REPLACE_OBJECTS="1")
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], env=env,
                          check=True, timeout=120, **kwargs)


def copy_checked_bundle(source: Path, target: Path, secrets: Scrubber) -> None:
    """Refuse a bundle containing redactable values, including in historic objects."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        pending, repo, objects = (stage / name for name in ("incoming.bundle", "git", "objects"))
        with open_regular(source) as src, pending.open("wb") as out:
            if os.fstat(src.fileno()).st_size > max_bytes():
                raise ValueError("Git bundle exceeds the export size limit")
            shutil.copyfileobj(src, out)
        if secrets.found(pending, bounded=True):
            raise ValueError("Git bundle contains redactable data")
        git("clone", "--quiet", "--mirror", str(pending), str(repo), capture_output=True)
        inventory = git("-C", str(repo), "cat-file", "--batch-all-objects",
                        "--batch-check=%(objectsize)", capture_output=True)
        if sum(map(int, inventory.stdout.splitlines())) > max_bytes():
            raise ValueError("Unpacked Git objects exceed the export size limit")
        with objects.open("wb") as out:
            git("-C", str(repo), "cat-file", "--batch-all-objects", "--batch",
                stdout=out, stderr=subprocess.PIPE)
        if secrets.found(objects, bounded=True):
            raise ValueError("Git objects contain redactable data")
        pending.replace(target)

"""Opt-in workspace history using a private Git directory in the agent sandbox."""

import asyncio
import logging
import re
import shlex
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from legion.git_bundle import copy_checked_bundle, git
from legion.harbor.repo_checkpoint import RepoCheckpoint
from legion.redact import Scrubber
from legion.worker.sync import DEFAULT_WORKDIR_EXCLUDE

log = logging.getLogger(__name__)

SNAPSHOT_REF = "refs/heads/snapshots"
MAX_FILE_BYTES = 32 << 20
TICK_TIMEOUT = 90
FINISH_TIMEOUT = 25
CANCEL_TIMEOUT = 2
PRIVATE_EXCLUDES = (".git", ".git/", ".env", ".env.*", ".legion/", ".aws/", ".ssh/", ".netrc",
                    ".npmrc", ".pypirc", ".git-credentials")
EXCLUDES = (*DEFAULT_WORKDIR_EXCLUDE, "target/")
GIT_ENV = """unset ${!GIT_@}
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 GIT_OPTIONAL_LOCKS=0
git() { command git -c core.hooksPath=/dev/null -c core.fsmonitor=false -c safe.directory="$PWD" "$@"; }
"""


def _pathspecs(patterns):
    return shlex.join(f":(exclude,glob)**/{p}{'**' if p.endswith('/') else ''}" for p in patterns)


def _capture_command(directory: str, published: str | None, final: bool, exclude: Sequence[str]) -> str:
    """Build a fresh index and export only changes since the last successful transfer."""
    omitted = shlex.join(f":(exclude,literal){path}" for path in exclude)
    return "bash -c " + shlex.quote(rf"""
        set -e
        umask 077
        test "$(pwd -P)" != /
        {GIT_ENV}
        repo={shlex.quote(directory)}
        if [[ ! -f "$repo/HEAD" ]]; then git init -q --bare "$repo"; fi
        git --git-dir="$repo" symbolic-ref HEAD {SNAPSHOT_REF}
        if [[ -f "$repo.bundle" ]]; then
            git --git-dir="$repo" fetch -q "$repo.bundle" {SNAPSHOT_REF}:{SNAPSHOT_REF}
            rm "$repo.bundle"
        fi
        scratch=$(mktemp -d "$repo/tick.XXXXXX")
        trap 'rm -rf -- "$scratch"' EXIT
        export LC_ALL=C
        find . -name .git -prune -fprintf "$scratch/markers" '%P\0' -o \
            \( -type l -o -type f -size -{MAX_FILE_BYTES + 1}c \) -fprintf "$scratch/eligible" '%P\0'
        # Exclude nested worktrees even if previously tracked. Paths may contain newlines.
        paths=(. {_pathspecs(PRIVATE_EXCLUDES)} {omitted})
        while IFS= read -r -d '' marker; do
            if [[ "$marker" == */.git ]]; then paths+=(":(exclude,literal)${{marker%/.git}}"); fi
        done < "$scratch/markers"
        snapshot() {{
            GIT_INDEX_FILE="$scratch/index" git --git-dir="$repo" --work-tree="$PWD" "$@"
        }}
        if snapshot rev-parse --verify -q HEAD >/dev/null; then snapshot read-tree HEAD; fi
        snapshot ls-files -z --cached -- "${{paths[@]}}" > "$scratch/candidates"
        snapshot ls-files -z --others --exclude-standard -- "${{paths[@]}}" \
            {_pathspecs(EXCLUDES)} >> "$scratch/candidates"
        # Tracked task inputs stay eligible even when ignored. A broken task index is optional.
        if [[ -e .git ]]; then
            git ls-files -z --cached -- "${{paths[@]}}" >> "$scratch/candidates" 2>/dev/null || :
        fi
        sort -zu -o "$scratch/candidates" "$scratch/candidates"
        sort -zu -o "$scratch/eligible" "$scratch/eligible"
        comm -z -12 "$scratch/candidates" "$scratch/eligible" > "$scratch/files"
        snapshot read-tree --empty
        if [[ -s "$scratch/files" ]]; then
            snapshot --literal-pathspecs add -f --pathspec-from-file="$scratch/files" --pathspec-file-nul
        fi
        if {'true' if final else 'false'} || ! snapshot rev-parse --verify -q HEAD >/dev/null ||
                ! snapshot diff --cached --quiet; then
            snapshot -c user.name=Legion -c user.email=snapshots@legion.invalid commit \
                -qm 'Workspace snapshot' --allow-empty --no-gpg-sign
        fi
        head=$(snapshot rev-parse HEAD)
        if [[ "$head" != "{published or ''}" ]]; then
            snapshot bundle create "$repo/export" {SNAPSHOT_REF}
            echo "legion-snapshot-head:$head"
        fi
    """)


def _prefer_durable(local: Path, durable: Path) -> bool:
    """Prefer readable durable history unless a complete local copy is available."""
    repo = durable.parent / "repo.git"
    try:
        git("clone", "--quiet", "--mirror", str(durable), str(repo), capture_output=True)
        git("-C", str(repo), "rev-parse", "--verify", SNAPSHOT_REF, capture_output=True)
    except subprocess.CalledProcessError as exc:
        if not local.is_file():
            raise
        log.warning("Using the node-local workspace bundle after durable restore failed (%s)",
                    type(exc).__name__)
        return False
    if not local.is_file():
        return True
    try:
        git("-C", str(repo), "fetch", "--quiet", str(local.resolve()),
            f"{SNAPSHOT_REF}:refs/heads/local-snapshot", capture_output=True)
        git("-C", str(repo), "merge-base", "--is-ancestor", SNAPSHOT_REF,
            "refs/heads/local-snapshot", capture_output=True)
    except subprocess.CalledProcessError:
        return True
    return False


class WorkspaceSnapshots:
    def __init__(self, interval: float, bundle: Path, secrets: Callable[[], set[str]],
                 *, checkpoint: RepoCheckpoint | None = None, exclude: Sequence[str] = ()):
        self.exclude = exclude
        self.interval, self.bundle, self.secrets = interval, bundle, secrets
        self.checkpoint = checkpoint
        self.task: asyncio.Task | None = None

    def start(self, environment):
        if self.task is None:
            self.directory = None
            self.published = None
            self.task = asyncio.create_task(self._periodic(environment))

    async def _restore(self, environment, stage, deadline):
        restored = stage / "previous.bundle"
        if (self.checkpoint and await self.checkpoint.transfer("load", restored, deadline=deadline)
                and await asyncio.to_thread(_prefer_durable, self.bundle, restored)):
            restored.replace(self.bundle)
        directory = "/tmp/legion-snapshots-" + uuid.uuid4().hex
        if self.bundle.is_file():
            await environment.upload_file(self.bundle, directory + ".bundle")
        self.directory = directory

    async def _tick(self, environment, deadline, *, final=False):
        self.bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.bundle.parent) as folder:
            stage = Path(folder)
            if self.directory is None:
                await self._restore(environment, stage, deadline)
            published = self.published if self.bundle.is_file() else None
            command = _capture_command(self.directory, published, final, self.exclude)
            result = await environment.exec(command, timeout_sec=60)
            if result.return_code:
                raise RuntimeError(f"snapshot Git command exited {result.return_code}")
            match = re.search(r"^legion-snapshot-head:([0-9a-f]{40,64})$", result.stdout or "", re.MULTILINE)
            if not match:
                return
            pending, checked = stage / "download", stage / "checked"
            await environment.download_file(self.directory + "/export", pending)
            await asyncio.to_thread(copy_checked_bundle, pending, checked, Scrubber.of(self.secrets()))
            checked.replace(self.bundle)
            if self.checkpoint and self.checkpoint.writable:
                await self.checkpoint.transfer("save", self.bundle, deadline=deadline)
            # A failed save leaves the head pending for the next tick, even without edits.
            self.published = match[1]

    async def _periodic(self, environment):
        while True:
            await asyncio.sleep(self.interval)
            try:
                async with asyncio.timeout(TICK_TIMEOUT) as timeout:
                    await self._tick(environment, timeout.when())
            except Exception as exc:
                if asyncio.current_task().cancelling():
                    return
                log.warning("Workspace snapshot failed (%s)", type(exc).__name__)

    async def cancel(self) -> bool:
        if self.task is not None:
            self.task.cancel()
            _, pending = await asyncio.wait({self.task}, timeout=CANCEL_TIMEOUT)
            if pending:
                log.warning("Workspace snapshot tick still stopping")
                return False
            self.task = None
        return True

    async def finish(self, environment):
        try:
            async with asyncio.timeout(FINISH_TIMEOUT) as timeout:
                if self.task is not None and await self.cancel():
                    await self._tick(environment, timeout.when(), final=True)
        except Exception as exc:
            log.warning("Final workspace snapshot failed (%s)", type(exc).__name__)

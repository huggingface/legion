"""Exchange source through the worker's private Git remote, without network credentials."""

import os
import subprocess
from pathlib import Path

REQUIRES = ["local_repo"]
SYSTEM_DEPENDENCIES = ["git"]
DEFAULT_PATH = "/tmp/team-code"
LIMIT = 24000


def _url():
    return os.environ["LEGION_LOCAL_REPO_URL"]


def _git(path, *args):
    env = {k: v for k, v in os.environ.items() if k not in {"GIT_DIR", "GIT_WORK_TREE"}}
    agent = env["LEGION_LOCAL_REPO_AGENT"]
    try:
        proc = subprocess.run(
            ["git", "--literal-pathspecs", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never",
             "-c", "protocol.ext.allow=never", "-c", f"user.name={agent}",
             "-c", f"user.email={agent}@legion.invalid", "-C", str(path), *args],
            env=env, capture_output=True, text=True, timeout=120, check=False,
        )
    except FileNotFoundError:
        raise RuntimeError("Git is not installed in this task environment") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("Git timed out; inspect the checkout before retrying") from None
    if proc.returncode:
        raise RuntimeError("Git failed: " + proc.stderr[-2000:].strip())
    return proc.stdout.strip()


def _checkout(path):
    root = Path(path).resolve()
    if not (root / ".git").is_dir() or (root / ".git").is_symlink():
        raise ValueError("Use a checkout created by local_repo.clone")
    if _git(root, "rev-parse", "--show-toplevel") != str(root):
        raise ValueError("The path must be the checkout root")
    if _git(root, "remote", "get-url", "origin") != _url():
        raise ValueError("The checkout does not use this run's local repository")
    return root


def clone(path: str = DEFAULT_PATH) -> dict:
    """Clone the team's local repository into a separate directory.

    This is for sharing source, not the task submission. Copy chosen changes back
    to the original task paths and run its checks. Each agent is graded separately.

    Args:
        path: empty destination, separate from the task's existing repository
    """
    root = Path(path).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("The clone destination must be absent or empty")
    root.parent.mkdir(parents=True, exist_ok=True)
    _git(root.parent, "clone", "--", _url(), str(root))
    agent = os.environ["LEGION_LOCAL_REPO_AGENT"]
    _git(root, "config", "user.name", agent)
    _git(root, "config", "user.email", f"{agent}@legion.invalid")
    return {"path": str(root), "commit": _git(root, "rev-parse", "HEAD")}


def status(path: str = DEFAULT_PATH) -> dict:
    """Show this checkout's branch, local changes and recent commits.

    Args:
        path: checkout created by local_repo.clone
    """
    root = _checkout(path)
    return {"status": _git(root, "status", "--short", "--branch"),
            "log": _git(root, "log", "-8", "--oneline", "--decorate")}


def diff(path: str = DEFAULT_PATH) -> dict:
    """Show local tracked changes and names of untracked files.

    Args:
        path: checkout created by local_repo.clone
    """
    root = _checkout(path)
    patch = _git(root, "diff", "HEAD", "--")
    return {"diff": patch[:LIMIT], "truncated": len(patch) > LIMIT,
            "untracked": _git(root, "ls-files", "--others", "--exclude-standard").splitlines()}


def commit(files: list[str], message: str, path: str = DEFAULT_PATH) -> dict:
    """Commit explicitly named source files in the collaboration checkout.

    Args:
        files: individual relative file paths, including tracked deletions
        message: commit message describing the change and its checks
        path: checkout created by local_repo.clone
    """
    root = _checkout(path)
    if not files or not message.strip():
        raise ValueError("Provide files and a nonempty commit message")
    if _git(root, "diff", "--cached", "--name-only"):
        raise ValueError("The index already has staged changes; inspect it before committing")
    for name in files:
        item = Path(name)
        if (not name or item.is_absolute() or ".." in item.parts or ".git" in item.parts
                or (root / item).is_dir() or any(c in name for c in "\n\r\x00")):
            raise ValueError("Name individual relative source files, not directories or Git metadata")
        if (root / item).is_symlink() or not (root / item).resolve().is_relative_to(root):
            raise ValueError("Source files must remain inside the checkout")
    _git(root, "add", "--", *files)
    _git(root, "commit", "--no-gpg-sign", "-m", message)
    return {"commit": _git(root, "rev-parse", "HEAD")}


def sync(path: str = DEFAULT_PATH) -> dict:
    """Fetch peer commits, fast-forwarding main only when it is clean and checked out.

    On a work branch this only fetches. Use shell Git to merge origin/main and
    resolve conflicts, preserving your changes; no automatic reset or rebase runs.

    Args:
        path: checkout created by local_repo.clone
    """
    root = _checkout(path)
    _git(root, "fetch", "origin")
    branch = _git(root, "branch", "--show-current")
    if branch == "main":
        if _git(root, "status", "--porcelain"):
            raise ValueError("Fetched peer commits; commit local work before merging origin/main")
        _git(root, "merge", "--ff-only", "origin/main")
    return {"branch": branch, "main": _git(root, "rev-parse", "origin/main")}


def publish(path: str = DEFAULT_PATH, branch: str = "main") -> dict:
    """Push this checkout's committed HEAD to a shared branch without force.

    A stale push is refused. Fetch and merge peer changes, resolving conflicts
    locally, before trying again. Publishing does not submit the task workspace.

    Args:
        path: checkout created by local_repo.clone
        branch: destination branch, main or a work branch such as agents/my-fix
    """
    root = _checkout(path)
    _git(root, "check-ref-format", "refs/heads/" + branch)
    _git(root, "push", "origin", "HEAD:refs/heads/" + branch)
    return {"branch": branch, "commit": _git(root, "rev-parse", "HEAD")}


TOOLS = {"clone": clone, "status": status, "diff": diff, "commit": commit,
         "sync": sync, "publish": publish}

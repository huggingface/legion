"""Work in the task folder as a checkout of the team's shared local repository.

For `local_repo` in shared-workspace mode (seed_repository/seed_commit/workspace): every agent's
task folder is a checkout of one team repository that started as the task source, and the team's
final `main` is its single submission. The team's Git metadata lives outside the task folder
(LEGION_LOCAL_REPO_GIT_DIR), so the task's own `.git` is never touched, and only these tools point
Git at it: plain `git` elsewhere behaves normally. Nothing here resets, rebases, force-pushes or
picks a whole side of a conflict.
"""

import os
import shlex
import subprocess
from pathlib import Path

REQUIRES = ["local_repo"]
SYSTEM_DEPENDENCIES = ["git"]
SETUP = ["attach"]
REMOTE = "team"
LIMIT = 24000


def _workspace():
    workspace = os.environ.get("LEGION_LOCAL_REPO_WORKSPACE")
    if not workspace:
        raise RuntimeError("local_repo is not in shared-workspace mode; use the local_repo tools")
    return Path(workspace)


def _shell():
    git_dir = shlex.quote("--git-dir=" + os.environ["LEGION_LOCAL_REPO_GIT_DIR"])
    return f"git {git_dir} {shlex.quote('--work-tree=' + str(_workspace()))} <command>"


def _git(*args, check=True):
    workspace = _workspace()
    agent = os.environ["LEGION_LOCAL_REPO_AGENT"]
    env = {**os.environ, "LC_ALL": "C", "GIT_DIR": os.environ["LEGION_LOCAL_REPO_GIT_DIR"],
           "GIT_WORK_TREE": str(workspace)}
    try:
        proc = subprocess.run(
            ["git", "--literal-pathspecs", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never",
             "-c", "protocol.ext.allow=never", "-c", f"user.name={agent}",
             "-c", f"user.email={agent}@legion.invalid", *args],
            cwd=workspace, capture_output=True, text=True, timeout=120, check=False, env=env,
        )
    except FileNotFoundError:
        raise RuntimeError("Git is not installed in this task environment") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("Git timed out; inspect the checkout before retrying") from None
    if check and proc.returncode:
        raise RuntimeError("Git failed: " + (proc.stdout + proc.stderr)[-2000:].strip())
    return proc


def _out(*args):
    return _git(*args).stdout.strip()


def _attached():
    head = _git("rev-parse", "--verify", "-q", "HEAD", check=False)
    remote = _git("config", "--get", f"remote.{REMOTE}.url", check=False)
    return head.returncode == 0 and remote.stdout.strip() == os.environ["LEGION_LOCAL_REPO_URL"]


def attach() -> dict:
    """Prepare this task folder as your checkout of the team repository (runs before you start).

    Idempotent: an existing checkout is kept with its commits and edits. A new one starts at the
    original task source on main; your files are not changed.
    """
    if _attached():
        return {"attached": True, "kept": True, "head": _out("rev-parse", "HEAD"), "shell_git": _shell()}
    _out("init", "-q")
    _out("symbolic-ref", "HEAD", "refs/heads/main")
    _out("remote", "add", REMOTE, os.environ["LEGION_LOCAL_REPO_URL"])
    _out("fetch", "-q", REMOTE, "main")
    _out("reset", "-q", "--mixed", os.environ["LEGION_LOCAL_REPO_SEED"])
    return {"attached": True, "kept": False, "head": _out("rev-parse", "HEAD"),
            "workspace": str(_workspace()), "shell_git": _shell()}


def status() -> dict:
    """Show your branch, edits not yet committed, and recent team commits.

    For other Git commands on the team checkout, use the shell_git form it returns (explicit
    --git-dir/--work-tree); plain git in other directories is unaffected.
    """
    return {"status": _out("status", "--short", "--branch"),
            "log": _out("log", "-8", "--oneline", "--decorate"), "shell_git": _shell()}


def diff() -> dict:
    """Show your uncommitted changes to tracked files and the names of new files."""
    patch = _out("diff", "HEAD", "--")
    return {"diff": patch[:LIMIT], "truncated": len(patch) > LIMIT,
            "untracked": _out("ls-files", "--others", "--exclude-standard").splitlines()}


def commit(files: list[str], message: str) -> dict:
    """Commit explicitly named files of the task folder. After a conflicted sync, this also
    completes the merge once every conflicted file is resolved and named.

    Args:
        files: individual paths relative to the task folder, including tracked deletions
        message: what the change does and how you checked it
    """
    root = _workspace().resolve()
    if not files or not message.strip():
        raise ValueError("Provide files and a nonempty commit message")
    merging = _git("rev-parse", "-q", "--verify", "MERGE_HEAD", check=False).returncode == 0
    if not merging and _out("diff", "--cached", "--name-only"):
        raise ValueError("The index already has staged changes; inspect it before committing")
    for name in files:
        item = Path(name)
        if (not name or item.is_absolute() or ".." in item.parts or ".git" in item.parts
                or (root / item).is_dir() or any(c in name for c in "\n\r\x00")):
            raise ValueError("Name individual relative files, not directories or Git metadata")
        if (root / item).is_symlink() or not (root / item).resolve().is_relative_to(root):
            raise ValueError("Files must remain inside the task folder")
    _out("add", "--", *files)
    unresolved = _out("diff", "--name-only", "--diff-filter=U")
    if unresolved:
        raise ValueError("Still conflicted (edit, then name them too): " + ", ".join(unresolved.splitlines()))
    _out("commit", "--no-gpg-sign", "-m", message)
    return {"commit": _out("rev-parse", "HEAD")}


def sync() -> dict:
    """Fetch the team's main and merge it into your checkout.

    Commit your checked edits first. On a conflict, edit the marked regions keeping useful changes
    from both sides, test, then add and commit; never reset or discard a whole side.
    """
    conflicts = _out("diff", "--name-only", "--diff-filter=U")
    if conflicts:
        return {"ok": False, "stage": "conflict", "files": conflicts.splitlines(),
                "next": "Edit the marked regions, test, git add and git commit, then sync again."}
    dirty = _out("status", "--porcelain", "--untracked-files=no")
    if dirty:
        return {"ok": False, "stage": "uncommitted", "files": dirty.splitlines(),
                "next": "Commit your checked changes before syncing. No files were changed."}
    _out("fetch", "-q", REMOTE, "main")
    merged = _git("-c", "core.editor=true", "merge", "--no-edit", f"refs/remotes/{REMOTE}/main", check=False)
    if merged.returncode:
        return {"ok": False, "stage": "merge", "detail": (merged.stdout + merged.stderr)[-4000:],
                "next": "Resolve the conflicts by editing, test, git add and git commit, then sync again."}
    return {"ok": True, "head": _out("rev-parse", "HEAD")}


def publish() -> dict:
    """Merge the team's latest main, then push your commits to the team's main (never forced).

    The team's final main is the submitted program. A refused push means a teammate published
    first: publish again to merge their work.
    """
    result = sync()
    if not result["ok"]:
        return result
    checked = _git("diff", "--check", f"refs/remotes/{REMOTE}/main", "HEAD", check=False)
    markers = [line for line in checked.stdout.splitlines() if "leftover conflict marker" in line]
    if markers:
        return {"ok": False, "stage": "conflict_markers", "detail": markers,
                "next": "Resolve the marked regions, test and commit before publishing."}
    pushed = _git("push", REMOTE, "HEAD:refs/heads/main", check=False)
    if pushed.returncode:
        return {"ok": False, "stage": "push", "detail": (pushed.stdout + pushed.stderr)[-4000:],
                "next": "A teammate may have published first. Publish again to merge their work."}
    return {"ok": True, "head": _out("rev-parse", "HEAD")}


TOOLS = {"attach": attach, "status": status, "diff": diff, "commit": commit,
         "sync": sync, "publish": publish}

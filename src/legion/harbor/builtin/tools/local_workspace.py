"""Work in the task folder as a checkout of the team's shared repository (resources.local_repo).

Every agent's task folder is a checkout of one team repository, and the team's final `main` is
its single submission. `main` started as the task source (a prepared seed) or as one empty commit
(no seed): then the folder's starter files stay untracked, and only committed files are
submitted. The worker's gateway serves the repository (LEGION_LOCAL_REPO_URL). The team's Git
metadata lives outside the task folder (LEGION_LOCAL_REPO_GIT_DIR), so the task's own `.git` is
never touched, and only these tools and their shell_git form point Git at it: plain `git`
elsewhere behaves normally. Its config, readable by its owner only, holds the Trial's token
(LEGION_LOCAL_REPO_TOKEN, already in the agent's env) as a header for the team URL only, so any
Git 2.9+ sends it and no argument carries it. Each tool first attaches the folder when needed: a
new checkout starts at the seed commit with the files left as they are. Nothing here resets a
checkout's work, rebases, force-pushes or picks a whole side of a conflict.
"""

import os
import shlex
import subprocess
from pathlib import Path

REQUIRES = ["local_repo", "gateway"]
REMOTE = "team"
LIMIT = 24000
UNTRACKED_HINT = (
    "Untracked files block sync. If they are your own checked work, name them explicitly "
    "in local_workspace.commit. Move ignored or other blocking copies to a fresh backup "
    "directory outside the task folder. Leave unchanged starter files and all reference "
    "executables untracked. Run local_workspace.sync again, resolve any conflicts, test "
    "and commit the resolutions before local_workspace.publish."
)


def _workspace():
    return Path(os.environ["LEGION_LOCAL_REPO_WORKSPACE"])


def _shell():
    git_dir = shlex.quote("--git-dir=" + os.environ["LEGION_LOCAL_REPO_GIT_DIR"])
    return f"git {git_dir} {shlex.quote('--work-tree=' + str(_workspace()))} <command>"


def _git(*args, check=True):
    workspace = _workspace()
    agent = os.environ["LEGION_LOCAL_REPO_AGENT"]
    env = {**os.environ, "LC_ALL": "C", "GIT_TERMINAL_PROMPT": "0",
           "GIT_DIR": os.environ["LEGION_LOCAL_REPO_GIT_DIR"], "GIT_WORK_TREE": str(workspace)}
    try:
        proc = subprocess.run(
            ["git", "--literal-pathspecs", "-c", "core.hooksPath=/dev/null",
             "-c", "protocol.file.allow=never", "-c", "protocol.ext.allow=never",
             "-c", f"user.name={agent}", "-c", f"user.email={agent}@legion.invalid", *args],
            cwd=workspace, capture_output=True, timeout=120, check=False, env=env,
        )
    except FileNotFoundError:
        raise RuntimeError("Git is not installed in this task environment") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("Git timed out; inspect the checkout before retrying") from None
    # Preserve literal paths in -z output, including carriage returns.
    proc.stdout = os.fsdecode(proc.stdout)
    proc.stderr = os.fsdecode(proc.stderr)
    if check and proc.returncode:
        raise RuntimeError("Git failed: " + (proc.stdout + proc.stderr)[-2000:].strip())
    return proc


def _out(*args):
    return _git(*args).stdout.strip()


def _attach():
    """Make the task folder a checkout of the team repository once. True: it already was."""
    url = os.environ["LEGION_LOCAL_REPO_URL"]
    kept = _git("rev-parse", "--verify", "-q", "HEAD", check=False).returncode == 0
    if not kept:
        _out("init", "-q")
        _out("symbolic-ref", "HEAD", "refs/heads/main")
        _git("remote", "remove", REMOTE, check=False)  # left by an interrupted attach
        _out("remote", "add", REMOTE, url)
    else:
        old = _git("config", "--get", f"remote.{REMOTE}.url", check=False).stdout.strip()
        if old != url:  # a restarted worker's gateway
            _out("remote", "set-url", REMOTE, url)
            _git("config", "--remove-section", f"http.{old}", check=False)  # its old token
    # The Trial's token, for every Git on this checkout (Git 2.9+; the GIT_CONFIG_* variables
    # need 2.31). Checked each time, so a new Trial's token replaces the old one; written only
    # when it changed, so parallel tool calls do not race for the config's lock.
    key = f"http.{url}.extraHeader"
    header = "X-World-Token: " + os.environ["LEGION_LOCAL_REPO_TOKEN"]
    if _git("config", "--get-all", key, check=False).stdout.strip() != header:
        (Path(os.environ["LEGION_LOCAL_REPO_GIT_DIR"]) / "config").chmod(0o600)  # Git keeps it
        _out("config", "--replace-all", key, header)
    if not kept:
        _out("fetch", "-q", REMOTE, "main")
        _out("reset", "-q", "--mixed", os.environ["LEGION_LOCAL_REPO_SEED"])  # the index only
    return kept


def attach() -> dict:
    """Prepare this task folder as your checkout of the team repository (the other tools do
    this themselves when needed).

    Idempotent: an existing checkout is kept with its commits and edits. A new one starts at
    main's first commit, and your files are not changed. That commit is the task source, or empty:
    then your starter files stay untracked (status shows them as ??), and only files committed
    and published are in the team's submission.
    """
    kept = _attach()
    return {"attached": True, "kept": kept, "head": _out("rev-parse", "HEAD"),
            "workspace": str(_workspace()), "shell_git": _shell()}


def status() -> dict:
    """Show your branch, edits not yet committed, and recent team commits.

    For other Git commands on the team checkout, use the shell_git form it returns (explicit
    --git-dir/--work-tree); plain git in other directories is unaffected. Sync and publish with
    these tools.
    """
    _attach()
    return {"status": _out("status", "--short", "--branch"),
            "log": _out("log", "-8", "--oneline", "--decorate"), "shell_git": _shell()}


def diff() -> dict:
    """Show your uncommitted changes to tracked files and the names of new files."""
    _attach()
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
    _attach()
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
        raise ValueError("Still conflicted (edit, then name them too): "
                         + ", ".join(unresolved.splitlines()))
    _out("commit", "--no-gpg-sign", "-m", message)
    return {"commit": _out("rev-parse", "HEAD")}


def _untracked_collisions(upstream):
    """Check paths changed upstream, including ignored files Git might silently replace."""
    # A modification can overwrite a local copy if our branch deleted the tracked file.
    changed = _git("diff", "--no-renames", "--diff-filter=AMT", "--name-only", "-z",
                   f"HEAD...{upstream}", "--", check=False)
    if changed.returncode:  # e.g. no merge base: let merge report the actual error
        return []

    # Limit Git's walk to incoming paths and any files blocking their parent directories.
    # Passing a directory itself would enumerate unrelated ignored builds beneath it.
    root = _workspace().resolve()
    paths = set()
    for name in changed.stdout.split("\0")[:-1]:
        # Git lists nested repositories as a single path. Skip the task root's own .git.
        for parent in reversed(Path(name).parents[:-1]):
            item = root / parent
            if item.is_symlink() or item.is_file() or (item / ".git").exists():
                name = str(parent)
                break
        paths.add(name)

    # Bound argv for large changes. Use literal NUL-delimited names until JSON display.
    paths = sorted(paths)
    blocked = []
    for i in range(0, len(paths), 128):
        names = _git("ls-files", "--others", "-z", "--", *paths[i:i + 128]).stdout
        blocked.extend(os.fsencode(n).decode("utf-8", "backslashreplace")
                       for n in names.split("\0")[:-1])
        if len(blocked) > 20:
            break
    return blocked


def sync() -> dict:
    """Fetch the team's main and merge it into your checkout.

    Workflow in bash: sync, edit and test, commit explicitly named files, then publish.
    For example, to add a source file:

    ```sh
    legion-tool local_workspace.sync --json '{}'
    mkdir -p src
    printf '%s\\n' 'print("Hello, world!")' > src/main.py
    legion-tool local_workspace.commit --json '{"files": ["src/main.py"], "message": "Add program entry point"}'
    legion-tool local_workspace.publish --json '{}'
    ```

    Check each JSON result before continuing, even if bash exits 0. A clean nothing_to_publish
    result needs no action; other failures need the recovery described in the result.
    Do not run `git init` or plain `git commit` in the task folder: those use the task's .git,
    NOT the shared team repository, whose Git metadata lives outside the folder.
    Commit only your own checked work via local_workspace.commit; leave unchanged starter
    files and all reference executables untracked. Teammates only see published commits.
    Back up valuable ignored files first because a merge can create paths that overwrite them.
    If sync or publish reports untracked, check files or the Git diagnostic in detail.
    Commit your own tested files or move local copies to a safe place outside the task folder,
    then sync again. On a conflict, edit the marked regions keeping useful changes
    from both sides, test, then commit them; never reset or discard a whole side.
    """
    _attach()
    conflicts = _out("diff", "--name-only", "--diff-filter=U")
    if conflicts:
        return {"ok": False, "stage": "conflict", "files": conflicts.splitlines(),
                "next": "Edit the marked regions, test and commit them, then sync again."}
    dirty = _out("status", "--porcelain", "--untracked-files=no")
    if dirty:
        return {"ok": False, "stage": "uncommitted", "files": dirty.splitlines(),
                "next": "Commit your checked changes before syncing. No files were changed."}
    _out("fetch", "-q", REMOTE, "main")
    upstream = f"refs/remotes/{REMOTE}/main"
    blocked = _untracked_collisions(upstream)
    if blocked:
        return {"ok": False, "stage": "untracked", "files": blocked[:20],
                "truncated": len(blocked) > 20,
                "detail": "Untracked files block incoming changes. No files were changed.",
                "next": UNTRACKED_HINT}
    merged = _git("-c", "core.editor=true", "merge", "--no-edit", "--no-overwrite-ignore",
                  upstream, check=False)
    if merged.returncode:
        detail = os.fsencode(merged.stdout + merged.stderr).decode("utf-8", "backslashreplace")
        # Git can generate conflict paths outside the upstream diff.
        if "untracked working tree files" in detail:
            return {"ok": False, "stage": "untracked", "detail": detail[:4000],
                    "next": UNTRACKED_HINT}
        return {"ok": False, "stage": "merge", "detail": detail[-4000:],
                "next": "Resolve the conflicts by editing, test and commit them, then sync again."}
    return {"ok": True, "head": _out("rev-parse", "HEAD")}


def _nothing_to_publish(*, synced, already_published=False):
    files = _git("status", "--porcelain", "--untracked-files=all").stdout.splitlines()
    stray = _workspace() / ".git"
    stray_git = stray.exists() or stray.is_symlink()
    detail = "0 commits pushed: none of your commits are ahead of team/main."
    if already_published:
        detail += " Your committed work is already on the team's main; do not redo it."
    if not synced:
        detail += " Tracked or staged changes prevented sync; no files were changed."
    if stray_git:
        detail += f" Found a separate task Git repository at {stray}; task-local commits are not shared."
    if files:
        hint = ("If any listed files are your own checked changes, commit only those files via "
                "local_workspace.commit, then run local_workspace.publish. Leave unchanged "
                "starter files and all reference executables untracked.")
    else:
        hint = "The workspace is clean and up to date; no further action is needed."
    return {"ok": False, "stage": "nothing_to_publish", "commits_pushed": 0,
            "head": _out("rev-parse", "HEAD"), "files": files[:20],
            "truncated": len(files) > 20, "stray_git": stray_git, "synced": synced,
            "detail": detail, "next": hint}


def publish() -> dict:
    """Merge the team's latest main, then push your commits to the team's main (never forced).

    The team's final main is the submitted program. A refused push means a teammate published
    first (publish again to merge their work) or a limit refused it (the result says what to do).
    Success includes commits_pushed; nothing_to_publish returns ok=false and commits_pushed=0,
    including when the workspace is clean and up to date. Publish never stages or commits
    untracked files. Collisions return untracked with the same recovery steps as sync.
    Tracked/staged edits prevent sync: with no unpublished commits,
    nothing_to_publish then reports synced=false. Commit only your own checked changes before
    retrying; unresolved merges return conflict. Leave unchanged starter files and all reference
    executables untracked.
    """
    _attach()
    tracking = f"refs/remotes/{REMOTE}/main"
    ahead_before = (int(_out("rev-list", "--count", f"{tracking}..HEAD"))
                    if _git("rev-parse", "-q", "--verify", tracking, check=False).returncode == 0
                    else None)
    result = sync()
    if not result["ok"]:
        if result["stage"] == "uncommitted" and ahead_before == 0:
            return _nothing_to_publish(synced=False)
        return {**result, "commits_pushed": 0}
    ahead = int(_out("rev-list", "--count", f"{tracking}..HEAD"))
    if not ahead:
        return _nothing_to_publish(synced=True, already_published=bool(ahead_before))
    checked = _git("diff", "--check", f"refs/remotes/{REMOTE}/main", "HEAD", check=False)
    markers = [line for line in checked.stdout.splitlines() if "leftover conflict marker" in line]
    if markers:
        return {"ok": False, "stage": "conflict_markers", "commits_pushed": 0, "detail": markers,
                "next": "Resolve the marked regions, test and commit before publishing."}
    pushed = _git("-c", "core.abbrev=40", "push", "--porcelain", REMOTE,
                  "HEAD:refs/heads/main", check=False)
    if pushed.returncode:
        detail = (pushed.stdout + pushed.stderr)[-4000:]
        if "local_repo policy" in detail or "HTTP 413" in detail:  # a hook's limit, upload_max
            undo = _shell().replace("<command>", f"reset refs/remotes/{REMOTE}/main")
            hint = ("A limit refused these commits (see detail), so publishing them again fails "
                    f"the same way. Undo your unpublished commits, keeping your files: {undo}. "
                    "Then commit only the files the program needs (no large or generated "
                    "files) and publish again.")
        else:
            hint = "A teammate may have published first (see detail): publish again."
        return {"ok": False, "stage": "push", "commits_pushed": 0, "detail": detail, "next": hint}
    for line in pushed.stdout.splitlines():
        if line.startswith("=\t"):
            return _nothing_to_publish(synced=True, already_published=True)
        if line.startswith(" \t"):
            # Count the accepted update: a teammate may have pushed some of our commits
            # between fetch and push, leaving fewer new commits than the earlier count.
            ahead = int(_out("rev-list", "--count", line.split("\t", 2)[2]))
    return {"ok": True, "head": _out("rev-parse", "HEAD"), "commits_pushed": ahead}


EXAMPLES = {"commit": {"files": ["src/main.py"], "message": "Add program entry point"}}

TOOLS = {"attach": attach, "status": status, "diff": diff, "commit": commit,
         "sync": sync, "publish": publish}

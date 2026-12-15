# Share one program through local Git

With the `local_repo` resource, a team edits one program together. The worker keeps a bare
Git repository. Each agent's task folder is a checkout of it, and the team's final `main` is
its single submission.

```yaml
resources:
  gateway: {}
  local_repo:
    workspace: /workspace   # the task folder inside each container
  message_board: {}
tools: [local_workspace.*, message_board.*]
```

Without a seed, `main` starts as one commit of the empty tree, the same commit on every run.
Each agent's starter files stay in its folder, untracked: none shows as deleted. Commit only
your own checked changes for the submission; leave unchanged starter files and all reference
executables untracked. They can stay in place unless they [block an incoming
change](#untracked-files-blocking-sync).

To start from the task source instead, set both `seed_repository` and `seed_commit` (the spec
refuses one without the other):

```yaml
resources:
  gateway: {}
  local_repo:
    seed_repository: /path/to/prepared/seed   # a Git repo whose main is the untouched task source
    seed_commit: 0123abcd...                   # the exact commit that main must be
    workspace: /app
```

Prepare that seed model-free from the task's own environment, so it matches what agents start
with. Prepared seeds and restored checkpoints must pass `git fsck --full`.
`seed_repository` is a path on the worker's host and nothing uploads it, so on Slurm or HF
Jobs it must already be there; the empty seed needs nothing on the host.

All agents must run on one worker, since each worker has its own repository. The spec refuses
a run of more than one worker: a role each, `agents_per_worker` below the count, or
`workers.max_extra`. The task image needs `git` 2.9 or newer: nothing installs it yet.
`workspace` must not contain or be inside `/tmp/legion-team-git` (so not `/tmp`), where the
checkout's Git metadata and token live.

## How agents reach it

Agents reach the repository only through the worker's gateway, as Git smart HTTP at
`$LEGION_LOCAL_REPO_URL` (`<gateway>/git/repo.git`). The gateway authenticates each call with
the Trial's token and passes the agent's name to the repository's hooks. The `local_workspace`
tools write the token (`$LEGION_LOCAL_REPO_TOKEN`) into the checkout's own Git config, as a
header for the repository's URL only, readable by its owner only. So the tools and their shell
form fetch and push with any Git 2.9 or newer. The file stays in the agent's container, which
has the token in its environment already. Nothing collects it, unless a task lists
`/tmp/legion-team-git` among its Harbor `artifacts`.

The first tool call turns the task folder into a checkout of `main` at its first commit
(`seed_commit`, or the empty seed), without changing its files. Its Git metadata stays outside
the folder (`/tmp/legion-team-git`). So the task's own `.git`, if any, is never touched, and
plain `git` elsewhere in the container is unaffected.

Agents use these tools:

- `commit` names files explicitly. It also completes a resolved merge.
- `sync` fetches and merges `main`, and never resets or rebases.
- `publish` syncs, then fast-forwards `main` when there are unpublished commits.
- `status` and `diff` show the checkout.

Invoke these through bash with `legion-tool`, following the built-in tool examples:
sync → edit and test → `local_workspace.commit` → `local_workspace.publish`. Do not run
`git init` or plain `git commit` in the configured task folder: those use its task-local `.git`,
not the shared team repository. Teammates only see published commits.

`publish` succeeds with `ok: true`, the published `head`, and `commits_pushed`. A no-op returns
`ok: false`, `stage: nothing_to_publish`, and `commits_pushed: 0`; this includes a clean,
up-to-date checkout, which needs no further action. The result reports the team checkout's
`head`, up to 20 file-status samples (`truncated` marks omitted entries), and whether a separate
task-local `.git` exists (`stray_git`). Untracked file samples are information, not a request
to commit starter/reference files. If the agent's commits are already on `main`, the detail
explicitly says its work is already shared and should not be recreated.

Untracked files and a task-local `.git` do not skip sync. Tracked or staged edits prevent sync;
when there are no unpublished commits, this returns `nothing_to_publish` with `synced: false`
and leaves the files untouched. Otherwise a no-op reports `synced: true`, after fetching and
merging teammates' changes. Conflicts, blocked merges, and refused pushes return their own
failure stage with recovery instructions. A returned `ok: false` can still have shell exit
code 0, so inspect the JSON result.

`status` also gives the shell form (`git --git-dir=... --work-tree=...`) for other Git
commands.

## Untracked files blocking sync

Both `sync` and `publish` check paths changed upstream since the merge base. If a path
collides with an untracked local file (even an ignored one), the tool stops before
merging with `ok: false`, `stage: untracked` and up to 20 blocking paths in `files`.
When `truncated` is true, retry after handling those paths to see the rest.

Git can also generate new paths during a merge, for example when resolving a directory
rename. The check cannot predict those paths, so back up valuable ignored files before
syncing. If Git itself refuses to overwrite untracked files, the tool returns
`stage: untracked` with Git's diagnostic in `detail`. In either case, `publish` reports
`commits_pushed: 0`.

1. For your own tested changes, use `local_workspace.commit` with those exact paths.
   Move other blocking copies, including ignored files, into a fresh backup directory
   outside the task folder. Keep starter files and reference executables out of commits.
2. Run `local_workspace.sync` again. Identical committed additions merge cleanly.
   If both agents added different content, combine the useful changes from both sides,
   test and use `local_workspace.commit` on the resolved files to complete the merge.
3. Compare any saved copies with the merged files and incorporate work you still need.
   Test and commit those changes before running `local_workspace.publish`.

## Policy and limits

The worker's own hooks enforce these rules. Nothing pushed can change them.
- Only branches can be pushed. Tags, deletions and rewrites are refused, so a stale push must
  merge first.
- `quota` (default 128 MiB) bounds the bytes all branches reach after a push: every version of
  every file, uncompressed. A push over it is refused with the total, so remove generated files
  (`node_modules/`, `.venv/`, build output) from those commits.
- A push to `main` is refused if its files would make `program.tar` larger than `export_max`
  (see Export), so the team always has a program that can be exported. A seed over that limit
  fails the run's start.
- At most 1000 branches: new branches are reserved like bytes, so concurrent pushes cannot pass
  the cap together.
- `upload_max` (default 20 MiB) caps one request's body.
- The gateway ends every call after 2 minutes. What a killed push leaves behind (its temporary
  objects, a branch lock) is removed by the next push once it is 3 minutes old.

Every push the hooks accept or refuse is logged with the agent's name. A push that passes
the hooks but loses the race to update the branch (a teammate published first) is refused by
Git and is not logged. Commit authors are chosen by the agents and prove nothing.

## Export

The export holds these files:
- `repository.bundle`: all refs.
- `repository.json`: the refs and the push log.
- `commit.json`: final `main`, the seed commit (the empty one without a seed) and the export
  status.
- `program.tar`: exactly `main`'s tree. The tree's `.gitattributes` cannot leave files out or
  rewrite them (`export-ignore`, `export-subst`, `eol`, `ident`, `working-tree-encoding` and
  filters are all off).

If `program.tar` would exceed `export_max` bytes (default 64 MiB, tar headers included), it
is not written, and `commit.json` says `"export": "too_large"`.

Each agent's Trial still grades its own folder. To get the team result, grade `program.tar`
once with the task's verifier. It may hold symlinks: extract it inside the grading container,
or with `tarfile.extractall(filter="data")`.

The host needs Git 2.39.1 or newer.

## Worker replacement and durable checkpoints

The bare repository and gateway run on the worker, outside the agents' containers. The
controller does not host Git. Before acknowledging a push, the gateway checkpoints all refs
and their complete history, the initial commit identity and the push log as one archive.
Snapshot creation uses the same push lock as exports; storage I/O runs after releasing that
lock. Uploads are serialized separately and carry increasing generations. Changed state is
also checkpointed during ordinary resource shutdown, with a 125-second shutdown budget.
Preemption bypasses resource shutdown: recovery relies on the checkpoints already acknowledged.
The seed repository is checkpointed when it starts, before any agent publishes. Restoring
an unchanged durable copy does not re-bundle or re-upload it; the next ref/log change does.

On Slurm, the checkpoint is an atomic file replacement at
`<run dir>/results/<swarm>/_checkpoints/local_repo.tar`, on the shared filesystem rather than
the worker's node-local `WORK_ROOT`. Without `LEGION_RESULTS_DIR`, a worker with a bucket uses
`<bucket>/<swarm>/_resources/local_repo/checkpoint.tar`. No credentials, Git configuration or
hooks are included. Runs without either storage destination retain their repository only in
the worker's state directory, as ordinary local Docker/Podman runs do.

Every worker restores and validates an existing durable checkpoint before serving Git, even
when node-local state remains from an earlier incarnation. The archive records a run identity
assigned by the controller and persisted with its swarm state (`LEGION_RUN_ID` on workers).
It is independent of authentication, so rotating `LEGION_TOKEN` preserves repository recovery.
A seed or run identity mismatch fails before installing any files. The original prepared seed
repository is not needed to restore. Branches, tags and the seed
identity survive, and new agents attach at the seed and merge current `main` with `sync` or
`publish`. Push policy still permits only fast-forward branch updates.

An unreadable or corrupt durable checkpoint fails startup instead of seeding an empty repository.
If no durable copy exists and local state belongs to an earlier run (including legacy state
without an identity), the worker moves that repo, initial marker, push log and quota state
into a `discarded-*` folder in its resource state directory, logs the saved path, and seeds
fresh. Keep that folder until its Git history has been recovered or is no longer needed.
Stale `tmp*` scratch directories on the node are cleaned on startup after four minutes;
`discarded-*` backups are retained.
Checkpoint writes publish only complete archives, and a failed checkpoint returns no push
success. Git may already have updated its refs locally. Retrying the push retries storage even when
Git considers the push up to date. Storage errors return HTTP 503 with a retry message.
Startup lists/downloads storage (up to four attempts with the shared Hub retry policy) and saves the
seed if needed; persistent storage errors fail startup. Each changed checkpoint creates a
full `git bundle --all` and uploads the complete archive, within the gateway's two-minute
request deadline. Storage clients run in disposable processes capped at 90 seconds; cancellation
kills the client and waits for it to be reaped, with up to two additional seconds for cleanup. Lock waits also
have deadlines. A server can finish a request it accepted before the client was killed.
These recovery archives are separate from the final exports above: `program.tar` and
`legion export` retain their existing formats.

The `message_board` resource has separate storage. A local board lives on the worker; a board
configured with `url` or `space` lives at that service. Repository checkpoints do not save or
restore a local board.

Checkpoint ownership is advisory across worker incarnations. Detecting a stale worker revokes
new writes and kills its active storage client. A partitioned worker can still write before
it learns it is stale, and a bucket server can commit an already accepted request afterwards.
The current bucket API has no conditional write primitive, so cross-worker compare-and-swap
fencing is not provided. Deployments must retire the previous worker before running a
replacement; intra-worker generation ordering does not replace that requirement.

Client generations do not guarantee the server's commit order: an older request accepted
before cancellation can finish after a newer upload, even from the same worker. The canonical
bucket object could then contain the older snapshot. Avoiding this window requires conditional
server-side writes or an immutable checkpoint journal; neither is provided here. Local atomic
renames publish only complete files. Staging files are owned and cleaned by the parent after
client cancellation, and abandoned shared-disk staging directories are swept once stale.

A **checkpoint belongs to another run** error is distinct from corruption and names the exact
shared file or bucket object. To resume the original run, restore its controller state and
`LEGION_RUN_ID`; live HF Jobs workers can supply the missing ID after a controller restart.
For a fresh run, prefer a new run directory/bucket prefix. If intentionally reusing storage,
retire all workers, back up the named checkpoint, and remove only that file/object before
restarting. Do not delete the rest of the run's results. Manually started workers using durable
`local_repo` must set a stable `LEGION_RUN_ID`; normal controller launches supply it automatically.

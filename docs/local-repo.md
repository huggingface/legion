# Share code through local Git

The `local_repo` resource starts a private Git remote on a worker. Agents clone it
into separate directories, exchange source commits, and integrate chosen changes
into their task files. The task's Harbor verifier still grades each agent's own
workspace; the collaboration repository is not a submission.

```yaml
resources:
  local_repo: {}
  message_board: {}
tools: [local_repo.*, message_board.*]
```

## Local runs

Use Docker or Podman, with Python 3 in the task image for the transport.
All agents sharing a repository must run on the same worker;
set `workers.agents_per_worker` to the team's size. Git runs on the worker and in
the task containers. Enable `local_repo.*` tools to have Legion install Git before
the first model call.
The remote is reached through a mounted Unix socket, with no network access,
repository credential, or Hub deployment.

## Agent workflow

The tools clone to `/tmp/team-code` by default:

```sh
legion-tool local_repo.clone --json '{}'
# Copy source into /tmp/team-code, leaving the original task files in place.
legion-tool local_repo.commit --json '{"files":["parser.py"],"message":"Handle quoted fields; checked empty input"}'
legion-tool local_repo.publish --json '{}'
legion-tool local_repo.sync --json '{}'
```

`status` shows the branch, changes and recent commits; `diff` shows tracked changes
and names untracked files. Each tool accepts `path` for another collaboration
checkout. Use shell Git for work branches, reviewing commits and resolving merge
conflicts. `publish(branch=...)` can publish a work branch instead of `main`.

Only branches can be pushed; tags and other refs are refused. Pushes cannot
replace or delete shared history. If a teammate advanced `main`,
fetch with `sync`, merge `origin/main` locally, resolve conflicts and test before
publishing again. The tools never reset, rebase or discard local changes.

Discuss proposed changes and test evidence on the board. Copy reviewed code back
to the task's required paths before finishing: another agent's commit does not
change your task workspace. The original task instructions and verifier remain
in force.

## Scope and artifacts

One worker has one repository; this resource does not connect repositories across
workers. It reuses state on the same worker and exports `repository.bundle` plus
`repository.json` with the final refs and agent-attributed push history. Task
checkouts, tests and reference solutions are not automatically copied into it.

The resource configures Git's SSH transport for its local remote inside each
agent's environment. Other SSH remotes are not available through that transport.

## Shared workspace

To have the whole team edit one program, seed the repository with the task source and make
each agent's task folder its checkout:

```yaml
resources:
  local_repo:
    seed_repository: /path/to/prepared/seed   # a Git repo whose main is the untouched task source
    seed_commit: 0123abcd...                   # the exact commit that main must be
    workspace: /app                            # the task folder inside each container
  message_board: {}
tools: [local_workspace.*, message_board.*]
```

Prepare the seed model-free from the task's own environment, so it matches what agents start
with. Before the first model call, `local_workspace.attach` turns each agent's task folder into a
checkout of `main` at `seed_commit`, without changing its files. Its Git metadata stays outside the
folder (`/tmp/legion-team-git`), so the task's own `.git`, if any, is never touched, and only the
`local_workspace` tools use it: plain `git` elsewhere in the container is unaffected. Agents
`commit`, `sync` (fetch and merge, never reset or rebase; `commit` completes a resolved merge) and
`publish` (merge, then fast-forward `main`) in place. The push policy is the same as above.

The team's final `main` is its submission: the export adds `program.tar` (`git archive` of `main`)
and `commit.json`. Each agent's Trial still grades its own folder; grade `program.tar` once with
the task's verifier for the team result.

# s3-aggregation

> [!WARNING]
> `team.yaml` cannot run on HF Sandbox with the pinned
> `python:3.12-slim` image. The unprivileged sandbox user (UID `>= 20000`,
> `HOME=/sbx/home`) cannot create `/logs` or install system packages. Pin a task
> revision with Node and Pi 1.5.0 preinstalled and [writable working and Harbor
> directories](../../docs/tasks.md#network-policies) (mode `1777`).

Each agent knows one number. The team shares numbers on a message board and submits
the full list in ascending order. [team.yaml](team.yaml) runs four agents on HF Sandbox.
See the [task guide](../../docs/tasks.md#s3-aggregation) for setup and launch instructions.

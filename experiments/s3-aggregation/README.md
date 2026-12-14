# s3-aggregation

> [!WARNING]
> The pinned `python:3.12-slim` image is incompatible with `hf-sandbox` on
> `huggingface_hub>=2.7.0`. UID 20000 cannot create `/logs` or install system packages.
> Before launching, pin a task revision with writable Harbor directories and a
> prebaked Node and Pi 1.5.0 installation. See the [image requirements](../../docs/tasks.md#network-policies).

Each agent knows one number. The team shares numbers on a message board and submits
the full list in ascending order. [team.yaml](team.yaml) runs four agents on HF Sandbox.
See the [task guide](../../docs/tasks.md#s3-aggregation) for setup and launch instructions.

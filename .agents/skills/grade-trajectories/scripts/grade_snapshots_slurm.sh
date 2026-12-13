#!/usr/bin/env bash
# sbatch copies the script into its spool. Submit from the Legion checkout.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export VENV="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}"
source scripts/slurm/podman-node.sh
trap 'set +e; podman_node_cleanup' EXIT
uv run --no-sync .agents/skills/grade-trajectories/scripts/grade_snapshots.py "$@"

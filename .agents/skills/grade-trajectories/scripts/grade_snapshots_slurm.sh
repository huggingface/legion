#!/usr/bin/env bash
# sbatch copies the script into its spool. Submit from the Legion checkout.
set -eu
source scripts/slurm/podman-node.sh
trap 'set +e; podman_node_cleanup' EXIT
uv run .agents/skills/grade-trajectories/scripts/grade_snapshots.py "$@"

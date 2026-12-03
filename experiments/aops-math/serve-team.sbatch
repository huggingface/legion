#!/bin/bash
# Serve a checkpoint stored on shared storage, mounted read-only into Pyxis.
#SBATCH --job-name=aops-team-vllm
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
: "${SWARM_CHECKPOINT:?Set SWARM_CHECKPOINT to an absolute shared-storage path}"
[[ "$SWARM_CHECKPOINT" = /* && -d "$SWARM_CHECKPOINT" ]] || {
  echo "Checkpoint must be an absolute directory visible on this GPU node" >&2
  exit 1
}
IMAGE=${IMAGE:-/fsx/anton/shared/images/vllm-openai-v0.32.0.sqsh}
PORT=${PORT:-8000}
mkdir -p "/scratch/$USER/hf"
export HF_HOME=/hf
echo "Serving $SWARM_CHECKPOINT on $(hostname -I | awk '{print $1}'):$PORT"
srun --overlap --container-image="$IMAGE" --no-container-mount-home \
  --container-mounts="/scratch/$USER/hf:/hf,$SWARM_CHECKPOINT:$SWARM_CHECKPOINT:ro" \
  --container-env=HF_HOME vllm serve "$SWARM_CHECKPOINT" --port "$PORT" \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'

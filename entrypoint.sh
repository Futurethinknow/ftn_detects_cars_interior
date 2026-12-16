#!/bin/bash
# Container entrypoint for the ftn_detects_cars_interior worker.
#
#   default                             → continuous worker against detections.cars_interior_work_queue
#   CARS_INTERIOR_POPULATE_QUEUE_ON_START=true → enqueue first # missing data
#   any arguments                       → passed straight to the ftn_detects_cars_interior CLI
set -euo pipefail

export WORKER_NAME="${WORKER_NAME:-od2-$(hostname)}"
export CARS_INTERIOR_WORKER_BATCH_SIZE="${CARS_INTERIOR_WORKER_BATCH_SIZE:-8}"
export CARS_INTERIOR_PIPELINE_VERSION="${CARS_INTERIOR_PIPELINE_VERSION:-qwen-cars-interior-v1}"
export CARS_INTERIOR_OUTPUT_DIR="${CARS_INTERIOR_OUTPUT_DIR:-/work/output}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}"
export HF_HOME="${HF_HOME:-/opt/hf_cache}"
# Reduce CUDA allocator fragmentation; memory is shared with the host on unified-memory GPUs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CARS_INTERIOR_SAM3_REPO="${CARS_INTERIOR_SAM3_REPO:-/opt/sam3}"
export CARS_INTERIOR_SAM3_CHECKPOINT="${CARS_INTERIOR_SAM3_CHECKPOINT:-/opt/models/sam3/sam3.pt}"
mkdir -p "$CARS_INTERIOR_OUTPUT_DIR" "$HF_HOME"

if [ "$#" -gt 0 ]; then
    exec ftn_detects_cars_interior "$@"
fi

echo "[entrypoint] ftn_detects_cars_interior worker"
echo "[entrypoint] WORKER_NAME=$WORKER_NAME"
echo "[entrypoint] CARS_INTERIOR_WORKER_BATCH_SIZE=$CARS_INTERIOR_WORKER_BATCH_SIZE"
echo "[entrypoint] CARS_INTERIOR_PIPELINE_VERSION=$CARS_INTERIOR_PIPELINE_VERSION"
echo "[entrypoint] CARS_INTERIOR_SAM3_CHECKPOINT=$CARS_INTERIOR_SAM3_CHECKPOINT"

if [ "${CARS_INTERIOR_POPULATE_QUEUE_ON_START:-false}" = "true" ]; then
    args=(--mode queue)
    [ -n "${QUEUE_LIMIT:-}" ]    && args+=(--limit "$QUEUE_LIMIT")
    echo "[entrypoint] Populating queue: ${args[*]}"
    ftn_detects_cars_interior "${args[@]}"
fi

exec ftn_detects_cars_interior --mode worker \
    --worker-name "$WORKER_NAME" \
    --batch-size "$CARS_INTERIOR_WORKER_BATCH_SIZE" \
    --continuous

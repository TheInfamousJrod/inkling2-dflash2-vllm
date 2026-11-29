#!/usr/bin/env bash
# Generic GPU launcher for thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2
# on any supported vLLM GPU (RTX 3090 / 4090 / 5090 / A6000 / H100 / B200) without
# requiring SM86-specific kernel flags or NVLink pair collectives.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-thinkingmachines/Inkling-2-Mini}"
DRAFT_DIR="${DRAFT_DIR:-incoai/Inkling-2-Mini-DFlash2}"
OVERLAY_DIR="${OVERLAY_DIR:-$HOME/.local/share/vllm-inkling2-dflash2-overlay}"
HF_HUB_DIR="${HF_HUB_DIR:-$HOME/.cache/huggingface/hub}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c}"
TP="${TP:-1}"
MAX_LEN="${MAX_LEN:-131072}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"

exec docker run --rm --name vllm-inkling2-dflash2 \
  --gpus all \
  --ipc=host --network host --shm-size 16g \
  -v "$HF_HUB_DIR:/root/.cache/huggingface/hub" \
  -v "$OVERLAY_DIR:/usr/local/lib/python3.14/dist-packages/vllm" \
  "$IMAGE" \
  "$MODEL_DIR" --served-model-name inkling-2-mini --host "$HOST" --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size "$TP" --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --compilation-config.mode=0 \
  --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":7}" \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling

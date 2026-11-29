#!/usr/bin/env bash
# Example TP4 launcher for thinkingmachines/Inkling-2-Mini (1,048,576 context) +
# incoai/Inkling-2-Mini-DFlash2 (k=7, sliding_window=2048) on 4x RTX 3090
# arranged as TWO NVLink4 pairs over PCIe: (rank 0 <-> rank 1) & (rank 2 <-> rank 3).
#
# Stacks on top of TheInfamousJrod/inkling2-sm86-lossless-tuning + vllm-nvlink-pair-comm.
# Also works with Apache 2.0 Inkling-2-Mini fine-tunes (e.g. nokeepai/Inkling-2-Mini-Prime
# or nokeepai/Inkling-2-Mini-Unbound) by pointing MODEL_DIR at that snapshot.
set -euo pipefail

: "${VLLM_API_KEY:?export VLLM_API_KEY first}"
MODEL_DIR="${MODEL_DIR:-thinkingmachines/Inkling-2-Mini}"
DRAFT_DIR="${DRAFT_DIR:-incoai/Inkling-2-Mini-DFlash2}"
HF_HUB_DIR="${HF_HUB_DIR:-$HOME/.cache/huggingface/hub}"
OVERLAY_DIR="${OVERLAY_DIR:-$HOME/.local/share/vllm-inkling2-dflash2-opt}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/vllm-inkling2-dflash2-tp4}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c}"
# IMPORTANT: Order devices so (0,1) share an NVLink bridge and (2,3) share an NVLink bridge!
GPU_SPEC="${GPU_SPEC:-\"device=0,1,2,3\"}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"

mkdir -p "$CACHE_DIR"

exec docker run --rm --name vllm-inkling2-dflash2-tp4 \
  --gpus "$GPU_SPEC" \
  --ipc=host --network host --shm-size 16g \
  -e VLLM_API_KEY="$VLLM_API_KEY" \
  -e NCCL_IB_DISABLE="1" \
  -e VLLM_TP4_HIERAR="1" \
  -e VLLM_TP4_HIER="1" \
  -e VLLM_TP4_HIER2SM="1" \
  -e VLLM_TP4_BLOCKS_H2SM="2" \
  -e VLLM_TP4_HIER_CE="1" \
  -e VLLM_TP4_CE_MIN_BYTES="262144" \
  -e VLLM_TP4_AG_CE="1" \
  -e VLLM_TP4_AG_CE_MIN_BYTES="262144" \
  -e VLLM_TP4_BLOCKS_AG="8" \
  -e VLLM_TP4_BLOCKS_HIER="32" \
  -e VLLM_SCONV_TAIL="1" \
  -e VLLM_SKINNY_GEMM="1" \
  -e VLLM_ATTN_RES_2PASS="1" \
  -e VLLM_ATTN_SPLITK="5" \
  -e INKLING2_FAR_ATTN="1" \
  -e VLLM_ATTN_SM86_TUNE="1" \
  -e VLLM_DECODE_SPLIT_MULT="2" \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH="0" \
  -e VLLM_HUMMING_STREAM_K="0" \
  -e VLLM_HUMMING_SM86_TUNE="/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia/ops/humming_v3_tp4.json" \
  -v "$HF_HUB_DIR:$HF_HUB_DIR:ro" \
  -v "$OVERLAY_DIR:/usr/local/lib/python3.14/dist-packages/vllm" \
  -v "$CACHE_DIR:/root/.cache" \
  "$IMAGE" \
  "$MODEL_DIR" --served-model-name inkling-2-mini --host "$HOST" --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 4 --max-model-len 1048576 \
  --max-num-seqs 4 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --compilation-config.mode=0 \
  --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":7}" \
  --prefix-cache-retention-interval 64 --enable-batch-sharded-sampling --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling

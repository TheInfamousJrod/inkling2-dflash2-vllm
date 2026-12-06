#!/usr/bin/env bash
# Wave 2 SM86 Champion: 4x RTX 3090 (2x NVLink4 pairs, 96 GB SM86, 330 W/card)
# thinkingmachines/Inkling-2-Mini (or nokeepai/Inkling-2-Mini-Prime v1.1 for 99.0% GSM8K & 1.89x faster CRUD-Bench)
# + SM86 Inkling Turbo v2 (vllm#70473 + W8=attn,wo_ud,draft + SM86 Humming FP8 draft head) + 1M BF16 KV (1,530,993 tok) + Vision
# IMPORTANT: Omit VLLM_USE_RUST_FRONTEND=1 on nightly-8586ccbcf so multimodal vision_input passes cleanly.
# Verified (Base): 10.01-10.20 ms/step, SB 306.3/474.5/520.1/175.1, 1M decode 237.0 / warm TTFT 0.717s,
#                  84/84 (100%) 1M recall, 80.00% MMLU, 97.5% GSM8K, 91.46% HumanEval+ (150/164), 100% CRUD-Bench, 74 C max
set -euo pipefail

GPUS="${GPUS:-0,1,2,3}"
MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/inkling-turbo-v2}"
VLLM_SITE="/usr/local/lib/python3.12/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name inkling-4x-turbo-v2-1m \
  --gpus "device=${GPUS}" \
  --ipc=host \
  --network host \
  --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_INKLING_W8=attn,wo_ud,draft \
  -e VLLM_DFLASH_LM_HEAD_QUANT=fp8 \
  -e VLLM_INKLING_SAME_STEP_FIX=1 \
  -e VLLM_GREEDY_LOCAL_ARGMAX=1 \
  -e VLLM_TRITON_SWA_3D=1 \
  -e VLLM_FAST_TEXT_EMBEDS=1 \
  -e VLLM_FUSED_TOPK_AG=1 \
  -e VLLM_SCONV_TAIL=1 \
  -e VLLM_ATTN_RES_2PASS=1 \
  -e INKLING2_FAR_ATTN=1 \
  -e VLLM_ATTN_SM86_TUNE=1 \
  -e VLLM_SKINNY_GEMM=1 \
  -e VLLM_DECODE_SPLIT_MULT=2 \
  -e VLLM_ATTN_SPLITK=5 \
  -e VLLM_HUMMING_STREAM_K=0 \
  -e VLLM_TP4_HIERAR=1 \
  -e VLLM_TP4_HIER=1 \
  -e VLLM_TP4_HIER2SM=1 \
  -e VLLM_TP4_HIER_CE=1 \
  -e VLLM_TP4_AG_CE=1 \
  -v "${HF_CACHE}:/root/.cache/huggingface/hub" \
  -v "${OVERLAY}:${VLLM_SITE}:ro" \
  vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c \
  "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --max-model-len 1048576 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --prefix-cache-retention-interval 64 \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --reasoning-parser inkling \
  --compilation-config.mode=0 \
  --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --compilation-config.max_cudagraph_capture_size=64 \
  --enable-batch-sharded-sampling \
  --speculative-config '{"method":"dflash","model":"incoai/Inkling-2-Mini-DFlash2","num_speculative_tokens":7}'

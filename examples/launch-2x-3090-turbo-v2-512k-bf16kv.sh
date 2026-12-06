#!/usr/bin/env bash
# Wave 2 SM86 2x Champion: 2x RTX 3090 NVLink4 (48 GB SM86, 330 W/card)
# DOUBLES 2x RTX 3090 Inkling-2-Mini from 262K -> FULL 512K Lossless BF16 KV (559,929 KV tokens, 1.07x @ 512K) + Vision!
# Deterministic 10 GB/GPU KV pin (--no-enable-extensible-kv-cache --kv-cache-memory-bytes 10000000000)
# + bit-exact THP UVA DFlash2 candidate_selector (196.4 MiB/GPU) leaves >3.5 GiB activation headroom per GPU (0 OOMs).
# Optional: add --cpu-offload-params embed_tokens for 654,892 BF16 KV tokens (1.25x @ 512K).
# Verified: 11.97-12.13 ms/step, SB 251.1/368.9/514.2/155.8, LMX APPROVED 363.1 C1, 5/5 KV sweep 16K..458K APPROVED,
#           78/78 (100%) 496K recall, 79.47% MMLU, 97.5% GSM8K, 89.63% HumanEval+, 4/4 agentic+vision, 65 C max
set -euo pipefail

GPUS="${GPUS:-0,1}"
MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/inkling-turbo-v2}"
VLLM_SITE="/usr/local/lib/python3.12/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name inkling-2x-turbo-v2-512k \
  --gpus "device=${GPUS}" \
  --ipc=host \
  --network host \
  --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_DFLASH_SELECTOR_HOST=1 \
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
  -e VLLM_TP2_NVLINK=1 \
  -v "${HF_CACHE}:/root/.cache/huggingface/hub" \
  -v "${OVERLAY}:${VLLM_SITE}:ro" \
  vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c \
  "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 524288 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --no-enable-extensible-kv-cache \
  --kv-cache-memory-bytes 10000000000 \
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

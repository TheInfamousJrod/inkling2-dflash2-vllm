# inkling2-dflash2-vllm

**Upstream vLLM bugfixes and SM86 CUDA-graph serving recipe for [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache 2.0 block-diffusion speculative drafter) on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its Apache 2.0 fine-tunes.**

- **4x RTX 3090 (TP4, 2x NVLink4 pairs, 1M ctx, Turbo stack):** **442.4 tok/s** verified `reasoning-v1` (**+34.9%** vs. DSpark 327.9 tok/s, surpassing `2x RTX 5090` at 440.5 tok/s; `9.63 ms/step`), **422.3 tok/s** verified `code-v1` (**+19.5%** vs. DSpark 353.4 / **+16.2%** vs. base DFlash2 363.3), **283.3 to 157.9 tok/s** across 16K to 900K KV-cache (6/6 depths strictly faster), **212.2 tok/s at 1,008K (1M) context** (`3/3` cold/warm recall), **10,902 tok/s** 16K prefill, and **533.5 tok/s** at `c=4` decode.
- **2x RTX 3090 (TP2, 1x NVLink4 pair, 262K ctx, Turbo stack):** **360.7 tok/s** verified `reasoning-v1` (**+62.0%** vs. DSpark 222.6 tok/s), **362.6 tok/s** verified `code-v1` (**+58.5%** vs. DSpark 228.7 / **+15.3%** vs. base DFlash2 314.5), **235.9 to 173.0 tok/s** across 16K to 200K KV-cache (4/4 depths strictly faster), and **9/9** Inference Matrix decode cells strictly faster (`+1.6%` to `+5.0%` steps/s even at `temp=1.0`).
- **100% target-lossless quality gate (`vllm-honest-bench` on 4x Turbo):** **80.00% MMLU-1140** (912/1140, 0 errors), **97.5% GSM8K-200**, **14/14 goldens**, **4/4 agentic checks** (`tool_roundtrip`, `parallel_tools`, `json_schema`, `vision_input`), **100% cold/warm recall from 16K to 1,008K (1M)**, bit-for-bit identical greedy SHA256 vs. baseline, and verified automatic fallback for `temp > 0` / logprobs / grammar / penalties.
- **Why this repo is separate from [`inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning):**
  1. DFlash2 requires downloading and loading an external **0.99 GB BF16** draft checkpoint (`incoai/Inkling-2-Mini-DFlash2`) alongside the base checkpoint (whereas Inkling-2-Mini's built-in DSpark drafter ships inside the base model).
  2. Patches 1 to 4 fix **universal upstream vLLM bugs** that cause `0.0%` acceptance on **any GPU** running `incoai/Inkling-2-Mini-DFlash2` in vLLM v1, not just RTX 3090 / SM86.
  3. It composes cleanly on top of either vanilla vLLM nightly or an `inkling2-sm86-lossless-tuning` overlay.

---

## VRAM and KV-Cache Accounting

- **Extra draft weight memory:** `incoai/Inkling-2-Mini-DFlash2` is a 5-layer BF16 Qwen3 block-diffusion drafter (`0.99 GB` on disk, `sliding_window=2048`, `block_size=8` -> `k=7`). Because `embed_tokens` and `lm_head` are shared with the target model, actual per-GPU weight overhead is modest (~0.4 to 1.0 GB depending on TP sharding).
- **Net BF16 KV-cache capacity (empirical on vLLM nightly `8586ccbcf`):** Despite the extra draft weights, DFlash2's compact sliding-window draft buffers actually yielded **more net BF16 KV cache** than built-in DSpark on our rigs:
  - **4x RTX 3090 (`gpu_mem=0.95`, 1M ctx):** **1,510,073 tokens (`1.44x`)** vs. 1.33M on DSpark (**+180K tokens**)
  - **2x RTX 3090 (`gpu_mem=0.96`, 262K ctx):** **387,141 tokens (`1.48x`)** vs. 360K on DSpark (**+27K tokens**)
  - On tight single-GPU 24 GB configs where every 500 MB matters, built-in DSpark remains the zero-extra-checkpoint option in `inkling2-sm86-lossless-tuning`.

---

## Root-Cause Breakdown: All 5 Fixes

Out of the box on vLLM nightly (`0.34.0rc1.dev1014+g8586ccbcf`), `incoai/Inkling-2-Mini-DFlash2` boots cleanly and then produces **0 / 57,288 accepted draft tokens (0.0% acceptance)** due to 4 upstream vLLM code bugs plus 1 `torch.compile` issue on SM86:

1. **Bug 1 (`v1/worker/gpu/spec_decode/eagle/eagle3_utils.py`): Wrong `+1` layer-ID shift.**  
   vLLM's generic DFlash branch adds `+1` to `dflash_config.target_layer_ids`, shifting Inkling-2-Mini's `[5, 23, 41, 48]` to `[6, 24, 42, 49]`. Inkling-2 captures pre-visit partial states at `(5, 23, 41)` plus post-final-norm at `48` (matching built-in DSpark and `incoai`'s SGLang reference). Fix: preserve `raw_ids` unchanged for `model_type in ("inkling2", "inkling2_loop")`.
2. **Bug 2 (`v1/worker/gpu/spec_decode/dflash/utils.py`): Uninitialized draft `embed_tokens` (`0%` acceptance).**  
   In single-PP mode, `maybe_share_target_embed` returns early when `not hasattr(draft_model, "has_own_embed_tokens")`. Because `DFlashQwen3ForCausalLM` never initializes `has_own_embed_tokens = False` and `incoai/Inkling-2-Mini-DFlash2` omits `embed_tokens` to share the target's table, `dflash_model.model.embed_tokens` is left as uninitialized random memory. Fix: set `dflash_model.has_own_embed_tokens = False` when absent before calling `maybe_share_target_embed`.
3. **Bug 3 (`v1/worker/gpu/spec_decode/dflash/utils.py` + `model_executor/models/qwen3_dflash.py`): Missing `embed_norm`.**  
   Inkling-2 applies `target_inner.embed_norm(embed_tokens(ids))`. Without aliasing and applying `embed_norm` in `DFlashQwen3Model.embed_input_ids`, draft input embeddings have the wrong scale.
4. **Bug 4 (`model_executor/models/qwen3_dflash2.py`): `selector_softcap_mode: "after_correction"` and `org_vocab_size`.**  
   `incoai/Inkling-2-Mini-DFlash2` sets `"selector_softcap_mode": "after_correction"` (apply `30.0 * tanh(scores / 30.0)` *after* `_score_edges`, not before) and uses padded vocab `201024` over Inkling-2's `200058` real vocab. Fix: honor `selector_softcap_mode` in `CandidateSelector.forward` and pass `org_vocab_size=min(target_vocab, draft_vocab)` to `LogitsProcessor`.
5. **Fix 5 (Launch Flag on SM86): `--compilation-config.mode=0 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY`.**  
   Target `Inkling2` already relies on custom CUDA/Triton kernels and `FULL_DECODE_ONLY` CUDA graphs rather than Inductor. Leaving default `torch.compile` (`mode=3`) active miscompiles `dflash_head` / `dflash2_candidate_selector` on SM86 (`0%` acceptance). Setting `mode=0` disables Inductor on the draft head while preserving **100% FULL CUDA graphs on both target Inkling-2 and the DFlash2 speculator**, immediately restoring **4.3 to 5.2 tok/pass** acceptance.

---

## Quickstart

### 1. Download the Apache 2.0 DFlash2 Draft Model (`0.99 GB`)
```bash
hf download incoai/Inkling-2-Mini-DFlash2
```

### 2. Apply the 4 Patches to an Isolated vLLM Overlay
Works on either a vanilla vLLM nightly package copy or an existing `inkling2-sm86-lossless-tuning` overlay (never modifies your original directory when using `--orig` / `--out`):

```bash
python3 apply_dflash2_patches.py \
  --orig ~/.local/share/vllm-inkling2-lossless-opt \
  --out  ~/.local/share/vllm-inkling2-dflash2-opt
```

### 2b. (Optional, Recommended) Apply the 5 Verified Turbo Patches (`apply_turbo_patches.py`)
Adds 5 env-var-gated, 100%-target-lossless optimizations that cut TP4 decode step time from `11.21 ms/step` down to **`9.63 to 9.94 ms/step`** (**+12.8%** engine step speed, 100% bit-exact greedy outputs, automatic fallback for `temp > 0` / logprobs / grammar / penalties, strictly faster across all 10 KV-cache depths from 16K to 900K):

```bash
python3 apply_turbo_patches.py \
  --orig ~/.local/share/vllm-inkling2-dflash2-opt \
  --out  ~/.local/share/vllm-inkling2-dflash2-turbo
```

Enable at launch with:
```bash
-e VLLM_GREEDY_LOCAL_ARGMAX=1 \
-e VLLM_DFLASH_LM_HEAD_QUANT=nvfp4 \
-e VLLM_TRITON_SWA_3D=1 \
-e VLLM_FAST_TEXT_EMBEDS=1 \
-e VLLM_FUSED_TOPK_AG=1
```

| Turbo Lever | Mechanism | Attribution |
|---|---|---|
| `VLLM_GREEDY_LOCAL_ARGMAX=1` | Vocab-parallel local argmax + fused Triton greedy rejection kernel; eliminates the 3.2 MB target `AllGather-CE` and full-vocab rejection scans on pure-greedy steps (`-0.65 ms/step`), with automatic full-vocab fallback for `temp > 0` / logprobs / grammar / penalties | Original (`greedy_local_argmax.py`) |
| `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` | Drafter-only online Marlin NVFP4 `lm_head` (`290.5 us -> 82.3 us` on TP4, `~-0.41 ms/step` on TP2); target `lm_head` stays 100% BF16 weights + FP32 `head_dtype` | Adapted from `uraniumchonk/llm-engine-qwen-optimization` (`E044`, Apache 2.0) + Inkling2 `head_dtype=None` drafter fix |
| `VLLM_TRITON_SWA_3D=1` | 3D split-KV Triton sliding-window attention for non-causal DFlash2 (`q_len <= 16`) | Adapted from `uraniumchonk/llm-engine-qwen-optimization` (`E042`, Apache 2.0) |
| `VLLM_FAST_TEXT_EMBEDS=1` | Fast text-only `embed_input_ids` path skipping multimodal mask copies on text decode | Adapted from `uraniumchonk/llm-engine-qwen-optimization` (`E046`, Apache 2.0) |
| `VLLM_FUSED_TOPK_AG=1` | Single fused AllGather of `[values, ids]` + `torch.topk` on `[M, k * tp]` in `LogitsProcessor.get_top_k_tokens` | Original |

### 3. Launch vLLM with Full CUDA Graphs on Target + Drafter
See `examples/launch-tp4-3090-dflash2.sh`, `examples/launch-tp2-3090-dflash2.sh`, or `examples/launch-generic-dflash2.sh`. The critical flags are:
```bash
--compilation-config.mode=0 \
--compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
--speculative-config '{"method":"dflash","model":"incoai/Inkling-2-Mini-DFlash2","num_speculative_tokens":7}'
```

### 4. Verify Acceptance (~15 seconds)
```bash
python3 tools/verify_dflash2_acceptance.py \
  --base-url http://127.0.0.1:8000 \
  --model inkling-2-mini \
  --api-key-env VLLM_API_KEY
```
Expected healthy output on Inkling-2-Mini: **~4.2 to 5.2 tok/pass** (`45%` to `60%` draft acceptance at `temp=0`).

---

## Verified LocalMaxxing Benchmarks (Lossless Stock NVFP4)

Hardware: ASUS WRX80E-SAGE, Threadripper PRO 3955WX, RTX 3090s at 330 W (+75/1965 MHz, `iommu=pt`, NVLink4 pairs, `Zagitta/gpu-unlock`, `inkling2-sm86-lossless-tuning` + `vllm-nvlink-pair-comm`), `temperature=0`, 3 iterations + 1 warmup, monitored at 1 Hz (< 76 C thermal guard). All 4 runs passed `validate-local` and server `dry-run` with `verifiedRun: true` and zero issues:

| Rig | Benchmark | DSpark (`k=7`) | Base DFlash2 | **Turbo DFlash2** | Gain vs. DSpark | TTFT | LocalMaxxing ID |
|---|---|---:|---:|---:|---:|---:|---|
| 4x RTX 3090 (TP4, 1M) | `reasoning-v1` | 327.9 tok/s | 425.3 tok/s | **442.4 tok/s** | **+34.9%** | 102.9 ms | `cmx3lbcib08xiny011qalsec8` |
| 4x RTX 3090 (TP4, 1M) | `code-v1` | 353.4 tok/s | 363.3 tok/s | **422.3 tok/s** | **+19.5%** | 106.2 ms | `cmx3lbd1y08xlny01qbx4qlyn` |
| 4x RTX 3090 (TP4, 1M) | KV-Cache 16K to 900K | 237.9 to 117.9 tok/s | 277.9 to 156.6 tok/s | **283.3 to 157.9 tok/s** (6/6 faster) | **+19.1% to +33.9%** | 128 to 3,536 ms | `cmx3lbdqq...` to `cmx3lbjzn...` (6/6) |
| 4x RTX 3090 (TP4, 1M) | 18-Cell Matrix (`c=4` 0/128K/256K) | 458.5 tok/s (`c=4`) | 494.8 / 416.0 / 337.5 | **533.5 / 410.3 / 346.8 tok/s** | **+16.4%** (`c=4`) | - | `cmx3lblzm08ywny010zvbkp89` |
| 2x RTX 3090 (TP2, 262K) | `reasoning-v1` | 222.6 tok/s | 342.9 tok/s | **360.7 tok/s** | **+62.0%** | 94.3 ms | `cmx3lbmg008zhny013ywqwf4a` |
| 2x RTX 3090 (TP2, 262K) | `code-v1` | 228.7 tok/s | 314.5 tok/s | **362.6 tok/s** | **+58.5%** | 98.7 ms | `cmx3lbmzn08zkny01tcsmterv` |
| 2x RTX 3090 (TP2, 262K) | KV-Cache 16K to 200K | 175.2 to 121.8 tok/s | 228.5 to 171.2 tok/s | **235.9 to 173.0 tok/s** (4/4 faster) | **+34.6% to +42.0%** | 154 to 680 ms | `cmx3lbp1o...` to `cmx3lbqrw...` (4/4) |
| 2x RTX 3090 (TP2, 262K) | 12-Cell Matrix (`c=4` 0/16K/64K) | - | 408.8 / 346.8 / 320.4 | **383.9 / 380.0 / 326.9 tok/s** (9/9 faster steps/s) | - | - | `cmx3lbrb7090jny01225ugiko` |

---

## Apache 2.0 Variant Compatibility & Quality-vs-Efficiency Matrix

Every Apache 2.0 Inkling-2-Mini fine-tune and LoRA adapter below was tested on the exact same DFlash2 stack on **both** rigs (local-only evals, never submitted under the stock model ID). Eliminating repetitive second-guessing loops in `Prime` and `Unbound` lowered token entropy enough to **increase DFlash2 acceptance (up to 5.19 tok/pass)** while cutting total tokens by 51% to 79%, reducing GPU thermal soak, and **improving** GSM8K, HumanEval+, and CRUD-Bench results:

### 4x RTX 3090 (`TP4`, 1M ctx, `concurrency=4`, all with DFlash2)

| Apache 2.0 Variant | Micro-Probe (12 Qs) | Native Tools / 128K Needle | GSM8K s1 (101 Qs) | HumanEval+ s1 (116 Qs) | CRUD-Bench s1 (8 Docker) | Peak Temp |
|---|---|---|---|---|---|---:|
| **Stock** (`thinkingmachines/Inkling-2-Mini`) | 12/12 (3,865 r-tok) | 8/8 (939t) / 2/2 | 96.04% (97/101), 770 tok/Q, 96.5s, 4.47 acc | 89.66% (104/116), 1,449 tok/Q, 221.1s, 4.81 acc | 7/8 (87.5%), 29t, 51,243t, 180.7s, 4.06 acc | 65 C |
| **`concise`** (`autotrust/inkling-2-mini-concise`) | 12/12 (2,492 r-tok, -35.5%) | 8/8 (994t) / 2/2 | 96.04% (97/101), 648 tok/Q (-15.9%), 87.1s, 4.41 acc | 90.52% (105/116, +1), 1,251 tok/Q (-13.7%), 191.3s, 4.89 acc | 7/8 (87.5%), 28t, 36,398t (-29.0%), 137.1s, 4.09 acc | 66 C |
| **`Prime`** (`nokeepai/Inkling-2-Mini-Prime`) | **12/12 (1,769 r-tok, -54.2%)** | **8/8 (748t) / 2/2** | **97.03% (98/101, +1), 340 tok/Q (-55.9%), 45.4s (2.13x), 4.84 acc** | **92.24% (107/116, +3), 654 tok/Q (-54.9%), 128.0s (1.73x), 5.19 acc** | **7/8 (87.5%), 27t, 22,038t (-57.0%), 92.6s (1.95x), 4.37 acc** | **64 C** |
| **`Unbound` v3** (`nokeepai/Inkling-2-Mini-Unbound`) | **12/12 (2,061 r-tok, -46.7%)** | **8/8 (718t) / 2/2** | **97.03% (98/101, +1), 374 tok/Q (-51.4%), 49.3s (1.96x), 4.73 acc** | **91.38% (106/116, +2), 673 tok/Q (-53.6%), 126.1s (1.75x), 4.88 acc** | **7/8 (87.5%), 25t, 18,822t (-63.3%), 83.5s (2.16x), 4.41 acc** | **64 C** |
| **`pi` LoRA** (`harness-hub/...-pi-adapted-preview`) | 11/12 (4,036 r-tok) | 8/8 (914t) / 2/2 | 97.03% (98/101, +1), 597 tok/Q (-22.5%), 91.7s, 4.45 acc | 88.79% (103/116, -1), 1,228 tok/Q (-15.3%), 223.6s, 4.98 acc | 7/8 (87.5%), **24t**, 25,318t (-50.6%), 114.1s, 4.24 acc | 65 C |

### 2x RTX 3090 (`TP2`, 262K ctx, `concurrency=4`, all with DFlash2, active wall time excluding cooldown pauses)

| Apache 2.0 Variant | Single Speed (`reason` / `code`) | Micro-Probe (12 Qs) | Native Tools / 128K Needle | GSM8K s1 (101 Qs) | HumanEval+ s1 (116 Qs) | CRUD-Bench s1 (8 Docker) | Peak Temp |
|---|---|---|---|---|---|---|---:|
| **Stock** (`Inkling-2-Mini`) | 342.9 / 329.4 tok/s | 11/12 (4,024 r-tok) | 8/8 (1,053t) / 2/2 | 96.04% (97/101), 675 tok/Q, 108.3s, 4.48 acc | 89.66% (104/116), 1,468 tok/Q, 226.3s, 5.06 acc | 6/8 (75.0%), 32t, 89,811t, 292.2s, 5.28 acc | 75 C |
| **`concise`** (`autotrust`) | **341.0 / 360.6 tok/s** | 12/12 (2,343 r-tok) | 8/8 (1,005t) / 2/2 | 96.04% (97/101), 610 tok/Q (-9.7%), 93.1s, 4.51 acc | 89.66% (104/116), 1,281 tok/Q (-12.7%), 210.9s, 4.83 acc | 7/8 (87.5%, +1), 32t, 38,403t (-57.2%), 167.4s, 4.08 acc | 73 C |
| **`Prime`** (`nokeepai`) | 230.9 / 298.1 tok/s | 11/12 (3,724 r-tok) | **8/8 (725t) / 2/2** | **97.03% (98/101, +1), 395 tok/Q (-41.5%), 71.2s, 4.68 acc** | **92.24% (107/116, +3), 706 tok/Q (-51.9%), 154.5s, 5.17 acc** | **7/8 (87.5%, +1), 25t, 19,057t (-78.8%), 116.2s (2.51x), 4.33 acc** | 75 C |
| **`Unbound` v3** (`nokeepai`) | 261.6 / 312.3 tok/s | **12/12 (2,413 r-tok)** | **8/8 (713t) / 2/2** | **97.03% (98/101, +1), 401 tok/Q (-40.6%), 71.3s, 4.54 acc** | **93.10% (108/116, +4), 656 tok/Q (-55.3%), 134.8s (1.68x), 4.87 acc** | **7/8 (87.5%, +1), 28t, 21,633t (-75.9%), 118.0s (2.48x), 4.18 acc** | **71 C** |
| **`pi` LoRA** (`harness-hub`) | 291.6 / 240.6 tok/s | 11/12 (4,449 r-tok) | 8/8 (881t) / 2/2 | 97.03% (98/101, +1), 534 tok/Q (-20.9%), 91.0s, 4.44 acc | **93.97% (109/116, +5)**, 1,089 tok/Q (-25.8%), 188.9s, 4.71 acc | 7/8 (87.5%, +1), **25t**, 23,205t (-74.2%), 121.5s, 4.29 acc | 73 C |

**Key Takeaway Across Both Rigs:**
- **`nokeepai/Inkling-2-Mini-Prime` + DFlash2** (safety intact) and **`nokeepai/Inkling-2-Mini-Unbound` v3 + DFlash2** (abliterated + Prime RL) strictly Pareto-dominate Stock on both 4x and 2x RTX 3090: higher GSM8K (97.03%), higher HumanEval+ (91.38% to 93.10% vs. 89.66%), faster/cleaner CRUD-Bench (7/8 vs. Stock's 6/8 loop on TP2, -57% to -79% agent tokens, 1.95x to 2.51x faster wall time), 8/8 tools, 2/2 128K needle recall, and cooler sustained GPU temps (`71 C` peak on TP2 Unbound).
- **`pi` LoRA** works cleanly alongside DFlash2 (`1.50M` KV on TP4, `381K` KV on TP2) and cuts CRUD-Bench turns to 24 to 25 (with a standout 93.97% TP2 HumanEval+), though active LoRA adds ~25% per-token speed overhead compared to merged `Prime` / `Unbound`.

---

## Credits & Companion Repositories

- **DFlash2 Draft Model:** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache 2.0)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0)
- **Tested Apache 2.0 Variants:** [`nokeepai/Inkling-2-Mini-Prime`](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime), [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound), [`autotrust/inkling-2-mini-concise`](https://huggingface.co/autotrust/inkling-2-mini-concise), [`harness-hub/Inkling-2-Mini-pi-adapted-preview`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-preview)
- **Companion Repos & Mirrors:**
  - **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
  - **Hugging Face Mirror & Collection:** [`ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning`](https://huggingface.co/datasets/ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
  - [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning) (Qwen4-35B-A3B SM86 Turbo v3 & SM120 RTX 5090 tuning toolkit)
  - [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning) (100% weight-lossless SM86 vLLM tuning toolkit, zero extra draft checkpoint)
  - [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm) (model-agnostic NVLink-pair and pure-PCIe user-space CUDA collectives)
  - [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests) (end-to-end speed, long-context recall, and quality benchmark suite)

## License
Apache 2.0.

# inkling2-dflash2-vllm

**Upstream vLLM bugfixes and SM86 CUDA-graph serving recipes (`Turbo v1` + Wave 2 `Turbo v2`) for [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache 2.0 block-diffusion speculative drafter) on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its Apache 2.0 fine-tunes.**

- **Dec 11 Upgrade: `vLLM 0.35.0rc1.dev840` + 10 SM86 PRs + [`RedHatAI/Inkling-2-Mini-speculator.dflash2`](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2) (3-layer BF16, 40% shallower than 5-layer `incoai`):**
  - **4x RTX 3090 (`dev840_sm86` + `RedHatAI` 3L, `32K` BF16 KV, `350 W` OC):** Sets a new Verified `b=1` LocalMaxxing record at **`490.2 tok/s` `reasoning-v1`** (`+10.8%` vs Nov 30 `442.4`, `497.7` peak, `95.7 ms` TTFT, `0.8762` NLL / **`99.08%`** top-1, ID `cmxjdqgi4006sqs012a7hh3h7`) and `1,036.1 tok/s` local `C4`; drop-in **`Prime v1.1`** hits **`1,341.1 tok/s` local `C4`** (`1,397.3` peak, `+26.2%`, `0.8748` NLL / `97.65%` top-1). On `Turbo v2` (`incoai` 5L, **`1M` BF16 KV + Vision**, `350 W` OC), Base hits Verified **`446.2 C1`** (`522.6` peak, ID `cmxjdqh99006wqs012eg6yymf`).
  - **2x RTX 3090 (`dev840_sm86` + `RedHatAI` 3L, `32K` / `80.9K` KV, `350 W` OC):** Sets Verified **`409.4 R1`** (`+13.5%`, `417.2` peak, `0.8753` NLL / `98.67%` top-1, ID `cmxjdqij80070qs01f7xzgq43`) and `862.4` local `C4` (`900.6` peak); `Turbo v2` (`512K` BF16 KV + Vision, `350 W` OC) lifts Base C1 **`+13.5%`** to Verified **`412.0 C1`** (`440.5` peak, ID `cmxjdqj7s0073qs01vybf16sf`).
  - **1x RTX 3090 (`dev840_sm86` + `RedHatAI` 3L, `32K` BF16 KV, `350 W` OC):** Takes **#1 Verified `1x RTX 3090`** on untouched official weights at **`265.3 R1 (+26.2%) / 247.4 C1 (+96.5%)`** (`0.8804` NLL / `98.67%` top-1, local `521.1 C4`, IDs `cmxjda8js004yqs015siwaoom`, `cmxjda9bk0051qs015170fzdz`) plus **#1 APPROVED Matrix** `cmxjdaavw005iqs01bcsmqb16` (`148.0 c1 / 275.6 c4 / 5,324` 16K prefill).
  - **6x RTX 3090 (`DP=3 x TP=2` over 3x direct NVLink4 pairs, `balanced` `1,800 W` cap):** First-ever `6x RTX 3090` Inkling-2-Mini deployment (`8 KV heads` blocks `TP=6`/`EP=6`; `DP=3 x TP=2` eliminates cross-pair PCIe traffic), hitting Verified **`342.0 R1 / 362.7 C1`** (`0.8753` NLL / `98.67%` top-1, `934.7` local `C4`, `66-74 C` BAR0 junc, `0` Xids, IDs `cmxjfhbwh009oqs016ac4j3ru`, `cmxjfhcsl009rqs010q9uytw2`) + first APPROVED 6x Matrix `cmxjfhd5t009uqs01pi7v2n5z`.
  - **Important `dev840` Compatibility Notes:** (1) On `vLLM 0.35.0rc1.dev840+`, use `RedHatAI` 3L (`use_cache: true`) rather than `incoai` 5L (`use_cache: false`, which hits `0.0%` acc on `dev840`; keep `incoai` 5L on `Turbo v2` `nightly-8586ccbcf` for `512K`/`1M` + Vision). (2) SM86 Triton rejects `fp8_e4m3` KV for Inkling2 (`vllm#70581`), so keep lossless `bfloat16` KV. (3) Pass `--no-enable-extensible-kv-cache` on tight 24 GB cards to reclaim `2-3 GiB` VRAM. (4) Always pin `CUDA_DEVICE_ORDER=PCI_BUS_ID` on heterogeneous hosts.
- **4x RTX 3090 (TP4, 2x NVLink4 pairs, 1M BF16 KV + Vision, Wave 2 `Turbo v2`):** Cuts verifier step time to **`10.01-10.20 ms/step`** (`9.47-9.62 ms/step` with `+120/+2200` OC on Prime v1.1), lifts `SPEED-Bench 1k c1/c2/c4` to **`306.3 / 474.5 / 520.1 tok/s`** (`554.3` on OC Prime v1.1), expands lossless BF16 KV to **`1,530,993` tokens (`1.46x @ 1M`)**, hits **`237.0 tok/s`** at `1,008K` (1M) decode with **`0.717s` warm 1M TTFT (`5.1x` faster than Turbo v1's `3.691s`)**, and clears every quality bar with zero loss (**`80.00%` MMLU-1140**, **`97.5%` GSM8K-200**, **`91.46%` HumanEval+ (`150/164`)**, **`100%` CRUD-Bench (`8/8`)**, **`84/84` (100%)** 1M cold+warm recall, `14/14` goldens, `4/4` agentic+vision, `74 C` peak).
- **2x RTX 3090 (TP2, 1x NVLink4 pair, doubled `262K -> 512K` lossless BF16 KV + Vision, Wave 2 `Turbo v2`):** More than doubles lossless BF16 KV capacity on 48 GB VRAM from `262K` to **`524,288` (`559,929` pinned KV tokens, `1.07x @ 512K`; up to `654,892` with `embed_tokens` UVA offload)** with zero OOMs, sets a new verified `APPROVED` LocalMaxxing `code-v1` mark of **`363.1 tok/s`**, clears all **5/5 `APPROVED` KV-cache depths (`16K` to `458K`)** and the **14-cell `APPROVED` Inference Matrix (`0..256K`, `427.0` max agg)**, hits **`251.1 / 368.9 / 514.2 tok/s`** on `SPEED-Bench 1k c1/c2/c4`, **`78/78` (100%)** 496K recall (`182.2 tok/s` decode), **`79.47%` MMLU-1140**, **`97.5%` GSM8K-200**, and **`89.63%` HumanEval+** at `65 C` max.
- **Why this repo is separate from [`inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning):**
  1. DFlash2 requires downloading and loading an external **0.99 GB BF16** draft checkpoint (`incoai/Inkling-2-Mini-DFlash2`) alongside the base checkpoint (whereas Inkling-2-Mini's built-in DSpark drafter ships inside the base model).
  2. Patches 1 to 4 fix **universal upstream vLLM bugs** that cause `0.0%` acceptance on **any GPU** running `incoai/Inkling-2-Mini-DFlash2` in vLLM v1, not just RTX 3090 / SM86.
  3. It composes cleanly on top of either vanilla vLLM nightly or an `inkling2-sm86-lossless-tuning` overlay (`Turbo v1` keeps 100% BF16 target attention; Wave 2 `Turbo v2` adds opt-in `VLLM_INKLING_W8` INT8 W8A16 dense projections, SM86 Humming FP8 `draft_lm_head`, `vllm#70473`, and THP UVA `candidate_selector` offload).

---

## VRAM and KV-Cache Accounting

- **Extra draft weight memory:** `incoai/Inkling-2-Mini-DFlash2` is a 5-layer BF16 Qwen3 block-diffusion drafter (`0.99 GB` on disk, `sliding_window=2048`, `block_size=8` -> `k=7`). Because `embed_tokens` and `lm_head` are shared with the target model, actual per-GPU weight overhead is modest (~0.4 to 1.0 GB depending on TP sharding).
- **Net lossless BF16 KV-cache capacity (empirical on vLLM nightly `8586ccbcf`):**
  - **4x RTX 3090 (`Turbo v2`, `gpu_mem=0.95`, 1M ctx + Vision):** **1,530,993 tokens (`1.46x @ 1M`)** vs. 1.49M on Turbo v1 and 1.33M on DSpark (**+200K tokens** vs. DSpark).
  - **2x RTX 3090 (`Turbo v2`, pinned `--no-enable-extensible-kv-cache --kv-cache-memory-bytes 10000000000`, `VLLM_DFLASH_SELECTOR_HOST=1`, 512K ctx + Vision):** **559,929 tokens (`1.07x @ 512K`, 0 OOMs)** vs. 387K (262K ceiling) on Turbo v1 and 360K on DSpark. Adding `--cpu-offload-params embed_tokens` reaches **654,892 tokens (`1.25x @ 512K`)**.
  - **Why pinning `10 GB/GPU` matters on `2x 512K`:** Disabling `extensible_kv_cache` removes its 4.0 GiB idle reservation, but leaving `--gpu-memory-utilization 0.95` uncapped over-allocates 643K KV and OOMs by 216 MiB during 4096-token prefill chunks. Combining `--no-enable-extensible-kv-cache --kv-cache-memory-bytes 10000000000`, `--max-num-batched-tokens 2048`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `VLLM_DFLASH_SELECTOR_HOST=1` (196.4 MiB/GPU bit-exact THP UVA selector offload) leaves >3.5 GiB activation headroom per GPU and passes full 496K recall and 458K LocalMaxxing KV sweeps with zero OOMs.
  - On tight single-GPU 24 GB configs where every 500 MB matters, built-in DSpark remains the zero-extra-checkpoint option in `inkling2-sm86-lossless-tuning`.

---

## Root-Cause Breakdown: All 5 Universal DFlash2 Fixes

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

### 2. Apply the 4 DFlash2 Patches to an Isolated vLLM Overlay
Works on either a vanilla vLLM nightly package copy or an existing `inkling2-sm86-lossless-tuning` overlay (never modifies your original directory when using `--orig` / `--out`):

```bash
python3 apply_dflash2_patches.py \
  --orig ~/.local/share/vllm-inkling2-lossless-opt \
  --out  ~/.local/share/vllm-inkling2-dflash2-opt
```

### 2b. Apply the 5 Target-Lossless Turbo v1 Patches (`apply_turbo_patches.py`)
Adds 5 env-var-gated, 100%-target-lossless optimizations (`VLLM_GREEDY_LOCAL_ARGMAX`, `E044` drafter-only `lm_head`, `E042` 3D Triton SWA, `E046` fast text embeds, `VLLM_FUSED_TOPK_AG`):

```bash
python3 apply_turbo_patches.py \
  --orig ~/.local/share/vllm-inkling2-dflash2-opt \
  --out  ~/.local/share/vllm-inkling2-dflash2-turbo
```

| Turbo v1 Lever | Mechanism | Attribution |
|---|---|---|
| `VLLM_GREEDY_LOCAL_ARGMAX=1` | Vocab-parallel local argmax + fused Triton greedy rejection kernel; eliminates the 3.2 MB target `AllGather-CE` and full-vocab rejection scans on pure-greedy steps (`-0.65 ms/step`), with automatic full-vocab fallback for `temp > 0` / logprobs / grammar / penalties | Original (`greedy_local_argmax.py`) |
| `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` (or `fp8` in v2) | Drafter-only online quantized `lm_head`; target `lm_head` stays 100% BF16 weights + FP32 `head_dtype` | Adapted from `uraniumchonk/llm-engine-qwen-optimization` (`E044`, Apache 2.0) + SM86 Humming FP8 fix in v2 |
| `VLLM_TRITON_SWA_3D=1` | 3D split-KV Triton sliding-window attention for non-causal DFlash2 (`q_len <= 16`) | Adapted from `uraniumchonk/llm-engine-qwen-optimization` (`E042`, Apache 2.0) |
| `VLLM_FAST_TEXT_EMBEDS=1` | Fast text-only `embed_input_ids` path skipping multimodal mask copies on text decode | Adapted from `uraniumchonk/llm-engine-qwen-optimization` (`E046`, Apache 2.0) |
| `VLLM_FUSED_TOPK_AG=1` | Single fused AllGather of `[values, ids]` + `torch.topk` on `[M, k * tp]` in `LogitsProcessor.get_top_k_tokens` | Original |

### 2c. (Recommended) Upgrade to Wave 2 Turbo v2 (`apply_turbo_v2_patches.py`)
Builds on top of `Turbo v1` and adds four env-var-gated Wave 2 capabilities (requires `lulakien/inkling2-mini-3090-recipe` only if enabling `VLLM_INKLING_W8` INT8 W8A16):

```bash
python3 apply_turbo_v2_patches.py \
  --orig ~/.local/share/vllm-inkling2-dflash2-turbo \
  --out  ~/.local/share/vllm-inkling2-dflash2-turbo-v2 \
  --lulakien-repo /path/to/inkling2-mini-3090-recipe
```

| Wave 2 Turbo v2 Lever | Env Var | Measured Impact |
|---|---|---|
| **SM86 Humming W8A16 FP8 `draft_lm_head`** | `VLLM_DFLASH_LM_HEAD_QUANT=fp8` | Fixes upstream `online/fp8.py` SM86 weight-only transpose stride bug; avoids the `-11.0%` `code-v1` acceptance-length drop (`4.408 -> 3.924`, `-4.8%` on local code probe `3.797 -> 3.615`) seen with `nvfp4` draft head at comparable step latency while leaving target `lm_head` untouched BF16 |
| **Online Per-Channel INT8 W8A16 Dense & Draft** | `VLLM_INKLING_W8=attn,wo_ud,draft` | Cuts 4x step time to `10.01-10.20 ms/step`, lifts `SPEED-Bench 1k c1` `+35.9%` (`306.3`), adds `+45.6K` lossless BF16 KV on 4x (`1,530,993`), holds exact `80.00%` MMLU (`912/1140`), `97.5%` GSM8K, `91.46%` HE+, `100%` CRUD-Bench |
| **Same-Step Short-Conv Prefix Fix (`vllm#70473`)** | `VLLM_INKLING_SAME_STEP_FIX=1` | Prevents recurrent short-conv state corruption when batched requests share a prefix within the same step; pairs with prefix cache retention to drop `1008K` warm TTFT `5.1x` (`3.691s -> 0.717s`) |
| **THP UVA `candidate_selector` Offload** | `VLLM_DFLASH_SELECTOR_HOST=1` | Bit-exact host-pinned 2 MB hugepage offload of DFlash2's `candidate_selector` table (`196.4 MiB/GPU`), enabling full `512K` lossless BF16 KV (`559,929` tok) + Vision on `2x RTX 3090` |

> **Frontend note on `nightly-8586ccbcf`:** Do **not** set `VLLM_USE_RUST_FRONTEND=1` on `vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c`. The Rust HTTP frontend on that nightly crashes immediately on multimodal `vision_input` requests. Omit it so the Python HTTP frontend handles text, tools, and native vision cleanly.

### 3. Launch vLLM with Full CUDA Graphs on Target + Drafter
- **Wave 2 Turbo v2 recipes (recommended):** `examples/launch-4x-3090-turbo-v2-1m-bf16kv.sh` (`4x` 1M + Vision) and `examples/launch-2x-3090-turbo-v2-512k-bf16kv.sh` (`2x` 512K + Vision).
- **100% BF16-attention Turbo v1 recipes:** `examples/launch-tp4-3090-dflash2.sh`, `examples/launch-tp2-3090-dflash2.sh`, or `examples/launch-generic-dflash2.sh`.

The core flags remain:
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

## Wave 2 Controlled Ablation Ladder (`4x RTX 3090`, 1M BF16 KV)

| Arm | Active Configuration | Step Time (ms) | Probe Code (tok/s) | LMX R1 / C1 Probe (tok/s) | KV Pool (Tokens) | NLL | Decision |
|---|---|---|---|---|---|---|---|
| **Arm I1** | `VLLM_DFLASH_LM_HEAD_QUANT=fp8` + BF16 attn + `vllm#70473` | 10.45-10.56 | 330.7 | 414.8 / 367.9 | 1,496,760 | 0.8805 | Baseline |
| **Arm I2** | `+ VLLM_INKLING_W8=attn` | 10.23-10.37 | 398.3 | **443.4** / 377.9 | 1,504,367 | 0.8717 | Keep |
| **Arm I3** | `+ VLLM_INKLING_W8=attn,wo_ud` | 10.21-10.35 | 367.0 | 427.4 / **438.9** | 1,517,680 | 0.8751 | Keep |
| **Arm I4** | `nvfp4` draft head + `W8=attn,wo_ud` | 10.13-10.33 | 350.1 | 452.2 / 381.1 | 1,517,680 | 0.8751 | **REJECTED** (`-11.0%` `code-v1` AL: `4.408 -> 3.924`, `-4.8%` local code AL: `3.797 -> 3.615` vs `fp8`) |
| **Arm I5 (Turbo v2)** | **`+ VLLM_INKLING_W8=attn,wo_ud,draft` + `fp8` head** | **10.06-10.16** | **402.0** | 435.5 / 429.0 | **1,530,993** | **0.8751** | **WINNER (Champion)** |

---

## Verified LocalMaxxing & Full-Suite Benchmarks (Stock `thinkingmachines/Inkling-2-Mini`)

Hardware: ASUS WRX80E-SAGE, Threadripper PRO 3955WX, RTX 3090s at 330 W (+75/1965 MHz, `iommu=pt`, NVLink4 pairs, `Zagitta/gpu-unlock`, `inkling2-sm86-lossless-tuning` + `vllm-nvlink-pair-comm`), `temperature=0`, 3 iterations + 1 warmup, monitored at 1 Hz (< 76 C thermal guard). All runs passed `validate-local` and server `dry-run` with `verifiedRun: true`:

| Rig & Stack | Benchmark | DSpark (`k=7`) | Turbo v1 DFlash2 | **Wave 2 Turbo v2** | TTFT / Warm 1M | LocalMaxxing ID |
|---|---|---:|---:|---:|---:|---|
| 4x RTX 3090 (TP4, 1M) | `reasoning-v1` / `code-v1` | 327.9 / 353.4 | **442.4 / 422.3** | 431.7 / 404.3 (Py HTTP, vision-safe) | 102.9 / 106.2 ms | `cmx3lbcib08xiny011qalsec8` / `cmx3lbd1y08xlny01qbx4qlyn` |
| 4x RTX 3090 (TP4, 1M) | `SPEED-Bench 1k c1/c2/c4` & `16k` | - | 225.4 / 422.6 / 483.3 | **306.3 / 474.5 / 520.1** (`175.1` 16k) | **0.717s** warm 1008K (`5.1x` faster) | Full suite (`84/84` recall, `237.0` 1M dec) |
| 4x RTX 3090 (TP4, 1M) | KV-Cache 16K to 900K & 18-Cell Matrix | 237.9-117.9 / 458.5 c4 | **283.3-157.9 / 533.5 c4** | 1.53M KV (`+45.6K`) | 128 to 3,536 ms | `cmx3lbdqq...` / `cmx3lblzm08ywny010zvbkp89` |
| 2x RTX 3090 (TP2, **512K** vs 262K) | `code-v1` (`reasoning-v1`) | 228.7 (222.6) | 362.6 (**360.7**) | **363.1 APPROVED** (359.9 R1; 365.5 probe) | 105.97 ms | **`cmxbaeofu001pnx01zvrkxfxj`** (`cmx3lbmg008zhny013ywqwf4a` R1) |
| 2x RTX 3090 (TP2, **512K**) | KV-Cache **16K to 458K** (5/5 APPROVED) | 175.2-121.8 (200K max) | 235.9-173.0 (200K max) | **5/5 APPROVED through 458K** (`78/78` 496K recall) | 3.996s warm 496K | `cmxbahlmg...` to `cmxbahmho0021nx016f66da81` |
| 2x RTX 3090 (TP2, **512K**) | 14-Cell Matrix (`0..256K`) & `SPEED-Bench` | - | 12-Cell (`0..64K`) | **14-Cell APPROVED (`427.0` agg)** / **514.2 SB c4** | `65 C` max | Full suite (`79.47%` MMLU, `97.5%` GSM8K) |

---

## Apache 2.0 Variant Compatibility & Quality-vs-Efficiency Matrix

Every Apache 2.0 Inkling-2-Mini fine-tune and LoRA adapter below was tested locally on the exact same DFlash2 stack (local-only evals, never submitted under the stock model ID).

### Wave 2 Main Brain Showdown (`4x RTX 3090`, 1M BF16 KV + Vision, `Turbo v2`)

| Model / Revision | Serving Mode | Step Time (ms) | Code (tok/s) | MMLU-1140 | GSM8K-200 | HumanEval+ (164Q, 6 shards) | CRUD-Bench (Shard 3, 8 Docker) | Goldens & Agentic |
|---|---|---|---|---|---|---|---|---|
| **Base** (`thinkingmachines/Inkling-2-Mini`, `ed40e7da`) | Full Turbo v2 (`W8` + FP8 head + BSS) | 10.01-10.20 | 377.9 | **80.00%** (912/1140) | 97.5% (113.3K tok, 142.6s) | 91.46% strict / 90.61% mean (4.30s/task) | 8/8 (100%), 34 calls, 27,902 tok, 74.1s | 14/14, 4/4 PASS |
| **`hermes-adapted` LoRA** (`harness-hub/...`, `df327d81`) | BF16 attn + FP8 head + `--enable-lora` (no W8, no BSS) | 12.57-12.68 (`+2.5 ms`) | 300.0 | 79.65% (908/1140) | 96.5% (93.6K tok, 137.7s) | 89.63% strict / 91.06% mean (4.25s/task) | **8/8 (100%), 27 calls**, 16,609 tok (-40.5%), 48.7s | 14/14, 3/4 (`json_schema` hit 512-tok budget) |
| **`Prime v1.1` (Merged)** (`nokeepai/Inkling-2-Mini-Prime`, `ea1732e3`) | **Full Turbo v2 (`W8` + FP8 head + BSS, 0 LoRA penalty)** | **10.06-10.19** | **469.3** | **79.91%** (911/1140) | **99.0%** (61.0K tok `-46.2%`, **76.0s** `1.88x`) | **91.46% strict / 91.85% mean** (**2.18s/task**, `2x` faster) | **8/8 (100%)**, 28 calls, **12,620 tok (`-54.8%`)**, **39.3s (`1.89x`)** | **14/14, 4/4 PASS** |

**Wave 2 Winner:** **`nokeepai/Inkling-2-Mini-Prime` v1.1 (`ea1732e3`)** runs full `Turbo v2` with zero LoRA penalty (`10.06-10.19 ms/step`, `469.3 tok/s` code), cuts GSM8K tokens `-46.2%` while lifting accuracy to `99.0%` (`0.000` invalid), completes `100%` CRUD-Bench in `39.3s` (`-54.8%` tokens), and hits `91.85%` mean HumanEval+ at half the latency. `harness-hub/Inkling-2-Mini-hermes-adapted` also hits `100%` CRUD-Bench in the fewest tool calls (`27`), but running unmerged PEFT LoRA adds `+2.5 ms/step` and prevents `VLLM_INKLING_W8` (`qkvr` shape mismatch) and batch-sharded sampling.

### Wave 1 Multi-Variant Reference (`Turbo v1` DFlash2, `concurrency=4`)

#### 4x RTX 3090 (`TP4`, 1M ctx)

| Apache 2.0 Variant | Micro-Probe (12 Qs) | Native Tools / 128K Needle | GSM8K s1 (101 Qs) | HumanEval+ s1 (116 Qs) | CRUD-Bench s1 (8 Docker) | Peak Temp |
|---|---|---|---|---|---|---:|
| **Stock** (`thinkingmachines/Inkling-2-Mini`) | 12/12 (3,865 r-tok) | 8/8 (939t) / 2/2 | 96.04% (97/101), 770 tok/Q, 96.5s, 4.47 acc | 89.66% (104/116), 1,449 tok/Q, 221.1s, 4.81 acc | 7/8 (87.5%), 29t, 51,243t, 180.7s, 4.06 acc | 65 C |
| **`concise`** (`autotrust/inkling-2-mini-concise`) | 12/12 (2,492 r-tok, -35.5%) | 8/8 (994t) / 2/2 | 96.04% (97/101), 648 tok/Q (-15.9%), 87.1s, 4.41 acc | 90.52% (105/116, +1), 1,251 tok/Q (-13.7%), 191.3s, 4.89 acc | 7/8 (87.5%), 28t, 36,398t (-29.0%), 137.1s, 4.09 acc | 66 C |
| **`Prime`** (`nokeepai/Inkling-2-Mini-Prime`) | **12/12 (1,769 r-tok, -54.2%)** | **8/8 (748t) / 2/2** | **97.03% (98/101, +1), 340 tok/Q (-55.9%), 45.4s (2.13x), 4.84 acc** | **92.24% (107/116, +3), 654 tok/Q (-54.9%), 128.0s (1.73x), 5.19 acc** | **7/8 (87.5%), 27t, 22,038t (-57.0%), 92.6s (1.95x), 4.37 acc** | **64 C** |
| **`Unbound` v3** (`nokeepai/Inkling-2-Mini-Unbound`) | **12/12 (2,061 r-tok, -46.7%)** | **8/8 (718t) / 2/2** | **97.03% (98/101, +1), 374 tok/Q (-51.4%), 49.3s (1.96x), 4.73 acc** | **91.38% (106/116, +2), 673 tok/Q (-53.6%), 126.1s (1.75x), 4.88 acc** | **7/8 (87.5%), 25t, 18,822t (-63.3%), 83.5s (2.16x), 4.41 acc** | **64 C** |
| **`pi` LoRA** (`harness-hub/...-pi-adapted-preview`) | 11/12 (4,036 r-tok) | 8/8 (914t) / 2/2 | 97.03% (98/101, +1), 597 tok/Q (-22.5%), 91.7s, 4.45 acc | 88.79% (103/116, -1), 1,228 tok/Q (-15.3%), 223.6s, 4.98 acc | 7/8 (87.5%), **24t**, 25,318t (-50.6%), 114.1s, 4.24 acc | 65 C |

#### 2x RTX 3090 (`TP2`, 262K ctx)

| Apache 2.0 Variant | Single Speed (`reason` / `code`) | Micro-Probe (12 Qs) | Native Tools / 128K Needle | GSM8K s1 (101 Qs) | HumanEval+ s1 (116 Qs) | CRUD-Bench s1 (8 Docker) | Peak Temp |
|---|---|---|---|---|---|---|---:|
| **Stock** (`Inkling-2-Mini`) | 342.9 / 329.4 tok/s | 11/12 (4,024 r-tok) | 8/8 (1,053t) / 2/2 | 96.04% (97/101), 675 tok/Q, 108.3s, 4.48 acc | 89.66% (104/116), 1,468 tok/Q, 226.3s, 5.06 acc | 6/8 (75.0%), 32t, 89,811t, 292.2s, 5.28 acc | 75 C |
| **`concise`** (`autotrust`) | **341.0 / 360.6 tok/s** | 12/12 (2,343 r-tok) | 8/8 (1,005t) / 2/2 | 96.04% (97/101), 610 tok/Q (-9.7%), 93.1s, 4.51 acc | 89.66% (104/116), 1,281 tok/Q (-12.7%), 210.9s, 4.83 acc | 7/8 (87.5%, +1), 32t, 38,403t (-57.2%), 167.4s, 4.08 acc | 73 C |
| **`Prime`** (`nokeepai`) | 230.9 / 298.1 tok/s | 11/12 (3,724 r-tok) | **8/8 (725t) / 2/2** | **97.03% (98/101, +1), 395 tok/Q (-41.5%), 71.2s, 4.68 acc** | **92.24% (107/116, +3), 706 tok/Q (-51.9%), 154.5s, 5.17 acc** | **7/8 (87.5%, +1), 25t, 19,057t (-78.8%), 116.2s (2.51x), 4.33 acc** | 75 C |
| **`Unbound` v3** (`nokeepai`) | 261.6 / 312.3 tok/s | **12/12 (2,413 r-tok)** | **8/8 (713t) / 2/2** | **97.03% (98/101, +1), 401 tok/Q (-40.6%), 71.3s, 4.54 acc** | **93.10% (108/116, +4), 656 tok/Q (-55.3%), 134.8s (1.68x), 4.87 acc** | **7/8 (87.5%, +1), 28t, 21,633t (-75.9%), 118.0s (2.48x), 4.18 acc** | **71 C** |
| **`pi` LoRA** (`harness-hub`) | 291.6 / 240.6 tok/s | 11/12 (4,449 r-tok) | 8/8 (881t) / 2/2 | 97.03% (98/101, +1), 534 tok/Q (-20.9%), 91.0s, 4.44 acc | **93.97% (109/116, +5)**, 1,089 tok/Q (-25.8%), 188.9s, 4.71 acc | 7/8 (87.5%, +1), **25t**, 23,205t (-74.2%), 121.5s, 4.29 acc | 73 C |

---

## Credits & Companion Repositories

- **DFlash2 Draft Model:** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache 2.0)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0)
- **Tested Apache 2.0 Variants:** [`nokeepai/Inkling-2-Mini-Prime`](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime), [`nokeepai/Inkling-2-Mini-Unbound`](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound), [`autotrust/inkling-2-mini-concise`](https://huggingface.co/autotrust/inkling-2-mini-concise), [`harness-hub/Inkling-2-Mini-hermes-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted), [`harness-hub/Inkling-2-Mini-pi-adapted-preview`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-preview)
- **Companion Repos & Mirrors:**
  - **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
  - **Hugging Face Mirror & Collection:** [`ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning`](https://huggingface.co/datasets/ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
  - [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning) (Qwen4-35B-A3B SM86 Turbo v4 & SM120 RTX 5090 tuning toolkit)
  - [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning) (100% weight-lossless SM86 vLLM tuning toolkit, zero extra draft checkpoint)
  - [`TheInfamousJrod/inkling2-sm120-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm120-lossless-tuning) (1x RTX 5090 SM120 CIRU+UVA 1M & Official 321K lossless tuning)
  - [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm) (model-agnostic NVLink-pair and pure-PCIe user-space CUDA collectives)
  - [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests) (end-to-end speed, long-context recall, and quality benchmark suite)

## License
Apache 2.0.

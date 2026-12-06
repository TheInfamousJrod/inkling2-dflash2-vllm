#!/usr/bin/env python3
"""
Build Inkling-2-Mini SM86 Wave 2 Turbo v2 overlay on top of an inkling2-dflash2-vllm overlay
(applies apply_turbo_patches.py first, then adds Wave 2 SM86 Turbo v2 patches).

Includes ALL Nov 30 Turbo v1 wins (VLLM_GREEDY_LOCAL_ARGMAX, E044 VLLM_DFLASH_LM_HEAD_QUANT,
E042 VLLM_TRITON_SWA_3D, E046 VLLM_FAST_TEXT_EMBEDS, VLLM_FUSED_TOPK_AG, MEOW timing) PLUS:
  1. vllm#70473 (VLLM_INKLING_SAME_STEP_FIX=1, default ON):
     Defer same-step prefix hits on short-conv state (fixes 26/50 concurrent prefix divergence),
     wired into BOTH SconvStateManager (VLLM_SCONV_TAIL=1) and SlidingWindowManager (VLLM_SCONV_TAIL=0).
  2. SM86 FP8 W8A16 draft_lm_head fix (VLLM_DFLASH_LM_HEAD_QUANT=fp8):
     Fixes Fp8PtpcOnlineLinearMethod(activation_quant_key=None) on <SM89 + Humming processed_weight_dims.
     Also supports VLLM_INKLING_DRAFT_HEAD_W8=1 (INT8 W8A16 Triton draft head) for fp8 vs int8 vs nvfp4 A/B.
  3. Online per-channel INT8 W8A16 dense projections (VLLM_INKLING_W8=attn[,wo_ud][,draft]):
     Quantizes 48-layer Inkling2 BF16 attention projections (qkvr, optional wo_ud) and optional DFlash2 body
     at load time (freeing BF16 originals before memory profiling, -450 to -1000 MB VRAM and -0.7 to -1.1 ms/step!),
     while preserving add_linear_lora() so PEFT LoRAs like hermes-adapted work seamlessly.
  4. 100% Bit-Exact THP UVA Host Offload:
     - VLLM_INKLING_EMBED_HOST=1: offloads 926 MB model.llm.embed to 2 MiB THP pinned host RAM via CUDA UVA.
     - VLLM_DFLASH_SELECTOR_HOST=1: offloads 207 MB DFlash2 candidate_selector codebooks to THP pinned host RAM via UVA.
  5. Memory & Prefill helpers (for 2x 3090 512K lossless BF16 KV & 4x 3090 1M):
     - In-place softcap in Inkling2LogitsProcessor.forward (eliminates duplicate warmup FP32 logits peak).
     - VLLM_KV_NON_TORCH_RESERVE_MB override in extensible_kv_cache.py.
     - VLLM_ATTN_RES_2PASS=1 (bit-exact 2-pass attn_res prefill from lulakien).
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

REF_LULAKIEN_INK = Path("./inkling-2-mini-2x3090/patches")


def must_replace(path: Path, old: str, new: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"[FAIL-FAST] {label}: expected 1 match in {path}, found {cnt}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [OK] {label}")


def patch_pr70473(out: Path) -> list[Path]:
    """Apply vllm#70473 same-step short-conv prefix hit deferral."""
    touched = []
    # 1. single_type_kv_cache_manager.py
    p = out / "v1/core/single_type_kv_cache_manager.py"
    must_replace(
        p,
        '        bounded_replay: bool = False\n        """DeepSeek-V4.1: replay the window instead of prefix caching it."""',
        '        bounded_replay: bool = False\n        """DeepSeek-V4.1: replay the window instead of prefix caching it."""\n'
        '        same_step_hits: bool = True\n'
        '        """Whether a request may hit blocks filled earlier in the same step (vllm#70473)."""',
        "PR 70473 SlidingWindowManager.Params.same_step_hits",
    )
    must_replace(
        p,
        """    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        self.num_retained_tokens = self.sliding_window_reach(self.manager_config)""",
        """    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        self.num_retained_tokens = self.sliding_window_reach(self.manager_config)
        self.same_step_hits = params.same_step_hits
        self.cached_blocks_this_step: set[BlockHashWithGroupId] = set()

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        num_cached_before = self.num_cached_block.get(request.request_id, 0)
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )
        if self.same_step_hits:
            return
        num_cached_after = self.num_cached_block.get(request.request_id, 0)
        blocks = self.req_to_blocks[request.request_id]
        for block in blocks[num_cached_before:num_cached_after]:
            if block.block_hash is not None:
                self.cached_blocks_this_step.add(block.block_hash)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        if (
            len(new_computed_blocks) > 0
            and new_computed_blocks[-1].block_hash in self.cached_blocks_this_step
        ):
            return self.block_pool.num_gpu_blocks + 1
        return super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )

    def new_step_starts(self) -> None:
        self.cached_blocks_this_step.clear()""",
        "PR 70473 SlidingWindowManager same-step hit deferral",
    )
    touched.append(p)

    # 2. sconv_swa_attn.py (BOTH SconvStateManager AND SlidingWindowManager paths!)
    p2 = out / "models/inkling/nvidia/sconv_swa_attn.py"
    must_replace(
        p2,
        '_SCONV_TAIL = _os.environ.get("VLLM_SCONV_TAIL", "0") == "1"',
        '_SCONV_TAIL = _os.environ.get("VLLM_SCONV_TAIL", "0") == "1"\n'
        '_SAME_STEP_FIX = _os.environ.get("VLLM_INKLING_SAME_STEP_FIX", "1") == "1"',
        "PR 70473 sconv_swa_attn flag",
    )
    must_replace(
        p2,
        """        if _SCONV_TAIL:
            return SconvStateManager.layer_config(
                spec,
                sliding_window=self.sliding_window,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
                max_in_flight_steps=vllm_config.max_concurrent_batches,
                num_lookahead_tokens=vllm_config.num_lookahead_tokens,
                hit_alignment_tokens=vllm_config.cache_config.block_size
                * (2 if str(vllm_config.cache_config.cache_dtype).startswith("fp8") else 1),
            )
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window
        )""",
        """        if _SCONV_TAIL:
            return SconvStateManager.layer_config(
                spec,
                sliding_window=self.sliding_window,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
                max_in_flight_steps=vllm_config.max_concurrent_batches,
                num_lookahead_tokens=vllm_config.num_lookahead_tokens,
                hit_alignment_tokens=vllm_config.cache_config.block_size
                * (2 if str(vllm_config.cache_config.cache_dtype).startswith("fp8") else 1),
                same_step_hits=not _SAME_STEP_FIX,
            )
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window, same_step_hits=not _SAME_STEP_FIX
        )""",
        "PR 70473 sconv_swa_attn same_step_hits=False",
    )
    touched.append(p2)
    return touched


def patch_sm86_fp8_lmhead(out: Path) -> list[Path]:
    """Fix VLLM_DFLASH_LM_HEAD_QUANT=fp8 on SM86 (<SM89)."""
    touched = []
    fp8_p = out / "model_executor/layers/quantization/online/fp8.py"
    must_replace(
        fp8_p,
        '        replace_parameter(layer, "weight", qweight.t())\n'
        '        replace_parameter(layer, "weight_scale", weight_scale)\n\n'
        '        self.fp8_linear.process_weights_after_loading(layer)',
        '        replace_parameter(layer, "weight", qweight.t())\n'
        '        replace_parameter(layer, "weight_scale", weight_scale)\n'
        '        if isinstance(self.fp8_linear, HummingFP8ScaledMMLinearKernel):\n'
        '            layer.processed_weight_dims = (0, 1)\n\n'
        '        self.fp8_linear.process_weights_after_loading(layer)',
        "SM86 FP8 Humming processed_weight_dims",
    )
    touched.append(fp8_p)

    lmh_p = out / "model_executor/layers/quantization/online/lm_head.py"
    must_replace(
        lmh_p,
        '_LM_HEAD_METHODS: dict[str, type[OnlineLinearBase]] = {\n'
        '    "fp8": Fp8PtpcOnlineLinearMethod,\n'
        '    "nvfp4": Nvfp4WeightOnlyOnlineLinearMethod,\n'
        '}',
        'def _fp8_lm_head_factory() -> OnlineLinearBase:\n'
        '    from vllm.platforms import current_platform\n\n'
        '    if current_platform.is_cuda() and not current_platform.has_device_capability(89):\n'
        '        return Fp8PtpcOnlineLinearMethod(activation_quant_key=None)\n'
        '    return Fp8PtpcOnlineLinearMethod()\n\n\n'
        '_LM_HEAD_METHODS: dict[str, object] = {\n'
        '    "fp8": _fp8_lm_head_factory,\n'
        '    "nvfp4": Nvfp4WeightOnlyOnlineLinearMethod,\n'
        '}',
        "SM86 FP8 lm_head activation_quant_key=None factory",
    )
    touched.append(lmh_p)
    return touched


def patch_w8_and_thp_uva(out: Path) -> list[Path]:
    """Install w8_gemm.py + THP UVA helper, wire into attention.py, model.py, and qwen3_dflash2.py."""
    touched = []
    # 1. Copy w8_gemm.py into vllm/models/inkling2/nvidia/ops/w8_gemm.py
    w8_dst = out / "models/inkling2/nvidia/ops/w8_gemm.py"
    shutil.copy2(REF_LULAKIEN_INK / "w8_gemm.py", w8_dst)
    # Append THP UVA offload helper to w8_gemm.py so both model.py and qwen3_dflash2.py can share it
    thp_helper = '''

def offload_param_to_thp_uva(owner, attr_name: str, param: torch.Tensor) -> torch.Tensor:
    """Move a parameter tensor to 2 MiB THP pinned host RAM and expose a CUDA UVA view.
    100% bit-exact; frees VRAM before memory profiling."""
    import ctypes
    import logging
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    host = torch.empty(param.shape, dtype=param.dtype, device="cpu", pin_memory=True)
    # Best-effort MADV_HUGEPAGE (14 on Linux x86_64) on the pinned host backing pages
    try:
        libc = ctypes.CDLL("libc.so.6")
        addr = host.data_ptr()
        nbytes = host.numel() * host.element_size()
        page = 4096
        aligned = addr & ~(page - 1)
        length = ((addr + nbytes - aligned + page - 1) // page) * page
        libc.madvise(ctypes.c_void_p(aligned), ctypes.c_size_t(length), ctypes.c_int(14))
    except Exception:
        pass
    host.copy_(param.data)
    setattr(owner, f"_thp_uva_host_{attr_name}", host)
    param.data = get_accelerator_view_from_cpu_tensor(host)
    torch.cuda.empty_cache()
    logging.getLogger(__name__).warning(
        "THP UVA host offload: %s shape=%s (%.1f MiB VRAM freed)",
        attr_name, tuple(host.shape), host.numel() * host.element_size() / (1024 * 1024),
    )
    return host
'''
    w8_dst.write_text(w8_dst.read_text(encoding="utf-8") + thp_helper, encoding="utf-8")
    touched.append(w8_dst)
    print("  [OK] Installed models/inkling2/nvidia/ops/w8_gemm.py + THP UVA helper")

    # 2. Wire VLLM_INKLING_W8 (attn, wo_ud) into models/inkling2/nvidia/attention.py WITH LoRA preserved!
    attn_p = out / "models/inkling2/nvidia/attention.py"
    must_replace(
        attn_p,
        "from .ops.linear import linear\n",
        "from .ops.linear import linear\n"
        "from .ops.w8_gemm import W8 as _W8, get_w8 as _get_w8, w8_linear as _w8_linear\n",
        "attention.py import w8_gemm",
    )
    must_replace(
        attn_p,
        """    def process_weights_after_loading(self) -> None:
        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)""",
        """    def process_weights_after_loading(self) -> None:
        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)
        if "attn" in _W8:
            _get_w8(self.qkvr)
        if "wo_ud" in _W8:
            _get_w8(self.wo_ud)""",
        "attention.py quantize qkvr / wo_ud at load",
    )
    must_replace(
        attn_p,
        """    def _project(
        self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor
    ) -> list[torch.Tensor]:
        # ``linear`` on the weight bypasses the layer (and a LoRA wrapper's
        # forward), so the LoRA deltas are added here (no-op without LoRA).
        weight = self.qkvr.weight
        if x_k is x_q and x_v is x_q:
            projected = linear(x_q, weight)
            add_linear_lora(self.qkvr, projected, x_q, range(6))
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        projected = linear(x_q, weight[: sum(self.q_side_splits)])
        k = linear(x_k, weight[q_side:k_end])
        v = linear(x_v, weight[k_end : k_end + kv_size])
        add_linear_lora(self.qkvr, projected, x_q, range(4))
        add_linear_lora(self.qkvr, k, x_k, [4])
        add_linear_lora(self.qkvr, v, x_v, [5])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]""",
        """    def _project(
        self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor
    ) -> list[torch.Tensor]:
        w8 = _get_w8(self.qkvr) if "attn" in _W8 else None
        if w8 is not None:
            q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
            k_end = q_side + kv_size
            if x_k is x_q and x_v is x_q:
                projected = _w8_linear(x_q, w8)
                add_linear_lora(self.qkvr, projected, x_q, range(6))
                return list(projected.split(self.split_sizes, dim=-1)[:6])
            projected = _w8_linear(x_q, w8, 0, sum(self.q_side_splits))
            k = _w8_linear(x_k, w8, q_side, k_end)
            v = _w8_linear(x_v, w8, k_end, k_end + kv_size)
            add_linear_lora(self.qkvr, projected, x_q, range(4))
            add_linear_lora(self.qkvr, k, x_k, [4])
            add_linear_lora(self.qkvr, v, x_v, [5])
            return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]
        weight = self.qkvr.weight
        if x_k is x_q and x_v is x_q:
            projected = linear(x_q, weight)
            add_linear_lora(self.qkvr, projected, x_q, range(6))
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        projected = linear(x_q, weight[: sum(self.q_side_splits)])
        k = linear(x_k, weight[q_side:k_end])
        v = linear(x_v, weight[k_end : k_end + kv_size])
        add_linear_lora(self.qkvr, projected, x_q, range(4))
        add_linear_lora(self.qkvr, k, x_k, [4])
        add_linear_lora(self.qkvr, v, x_v, [5])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]""",
        "attention.py _project W8 + LoRA",
    )
    must_replace(
        attn_p,
        """        out = linear(output, self.wo_ud.weight, out)
        add_linear_lora(self.wo_ud, out, output)
        return out""",
        """        w8_o = _get_w8(self.wo_ud) if "wo_ud" in _W8 else None
        if w8_o is not None:
            o_res = _w8_linear(output, w8_o)
            if out is not None:
                out.copy_(o_res)
            else:
                out = o_res
        else:
            out = linear(output, self.wo_ud.weight, out)
        add_linear_lora(self.wo_ud, out, output)
        return out""",
        "attention.py wo_ud W8 + LoRA",
    )
    touched.append(attn_p)

    # 3. Wire VLLM_INKLING_EMBED_HOST=1 (+ ensure in-place softcap) into models/inkling2/nvidia/model.py
    mod_p = out / "models/inkling2/nvidia/model.py"
    if "logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)" not in mod_p.read_text(encoding="utf-8"):
        must_replace(
            mod_p,
            "class Inkling2LogitsProcessor(LogitsProcessor):\n"
            '    """Use the low-M projection while preserving vocab gathering and softcaps."""\n\n'
            "    def _apply_head(",
            "class Inkling2LogitsProcessor(LogitsProcessor):\n"
            '    """Use the low-M projection while preserving vocab gathering and softcaps."""\n\n'
            "    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):\n"
            "        if self.logits_as_input:\n"
            "            return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)\n"
            "        logits = self._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)\n"
            "        if logits is not None:\n"
            "            if self.soft_cap is not None:\n"
            "                logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)\n"
            "            if self.scale != 1.0:\n"
            "                logits *= self.scale\n"
            "        return logits\n\n"
            "    def _apply_head(",
            "model.py in-place softcap in Inkling2LogitsProcessor",
        )
    else:
        print("  [OK] model.py in-place softcap (already in base)")
    must_replace(
        mod_p,
        """    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))""",
        """    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def process_weights_after_loading(self) -> None:
        import os as _os_emb
        if _os_emb.environ.get("VLLM_INKLING_EMBED_HOST", "0") == "1":
            from .ops.w8_gemm import offload_param_to_thp_uva
            offload_param_to_thp_uva(self, "embed_tokens", self.embed_tokens.weight)""",
        "model.py VLLM_INKLING_EMBED_HOST THP UVA offload",
    )
    touched.append(mod_p)

    # 4. Wire VLLM_DFLASH_SELECTOR_HOST=1 + "draft" in VLLM_INKLING_W8 + VLLM_INKLING_DRAFT_HEAD_W8=1 into qwen3_dflash2.py
    df_p = out / "model_executor/models/qwen3_dflash2.py"
    must_replace(
        df_p,
        """    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.candidate_logits_processor.get_top_k_tokens(
            self.lm_head, hidden_states, self.model.candidate_selector.top_k
        )


EntryClass = DFlash2Qwen3ForCausalLM""",
        """    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        import os as _os_df
        if _os_df.environ.get("VLLM_DFLASH_SELECTOR_HOST", "0") == "1":
            from vllm.models.inkling2.nvidia.ops.w8_gemm import offload_param_to_thp_uva
            sel = self.model.candidate_selector
            offload_param_to_thp_uva(sel, "predecessor_codebook", sel.predecessor_codebook)
            offload_param_to_thp_uva(sel, "successor_codebook", sel.successor_codebook)
        _w8_env = {c.strip() for c in _os_df.environ.get("VLLM_INKLING_W8", "").split(",") if c.strip()}
        if "draft" in _w8_env:
            from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
            from vllm.models.inkling2.nvidia.ops.w8_gemm import get_w8, w8_linear
            class _InkDraftW8Method(UnquantizedLinearMethod):
                def apply(self, layer, x, bias=None):
                    w8 = get_w8(layer)
                    out = w8_linear(x, w8)
                    return out if bias is None else out + bias
            n_df_w8 = 0
            for name, child in self.named_modules():
                w = getattr(child, "weight", None)
                if (
                    isinstance(child, LinearBase)
                    and not name.endswith("qkv_proj")
                    and type(child.quant_method) is UnquantizedLinearMethod
                    and w is not None and w.dim() == 2 and w.dtype == torch.bfloat16
                ):
                    get_w8(child)
                    child.quant_method = _InkDraftW8Method()
                    n_df_w8 += 1
            __import__("logging").getLogger(__name__).warning(
                "Inkling DFlash2 draft body W8: quantized %d linear modules at load", n_df_w8
            )

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head = _inkling_draft_w8_head(self)
        return self.candidate_logits_processor.get_top_k_tokens(
            head if head is not None else self.lm_head,
            hidden_states,
            self.model.candidate_selector.top_k,
        )


def _inkling_draft_w8_head(model: nn.Module):
    if __import__("os").environ.get("VLLM_INKLING_DRAFT_HEAD_W8", "0") != "1":
        return None
    head = model.__dict__.get("_ink_w8_head")
    if head is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        import copy
        from vllm.models.inkling2.nvidia.ops import w8_gemm as _w8
        lm = model.lm_head
        q, s = _w8.quantize(lm.weight.data)
        class _W8HeadMethod:
            def __init__(self, q, s, fb):
                self.q, self.s, self.fb = q, s, fb
            def apply(self, layer, x, bias=None):
                if bias is None and x.dim() == 2 and x.shape[0] <= _w8.MAX_M and x.dtype == torch.bfloat16:
                    return _w8.w8_gemm(x.contiguous(), self.q, self.s)
                return self.fb.apply(layer, x, bias)
        head = copy.copy(lm)
        head.quant_method = _W8HeadMethod(q, s, lm.quant_method)
        object.__setattr__(model, "_ink_w8_head", head)
        __import__("logging").getLogger(__name__).warning(
            "Inkling DFlash2 draft lm_head: INT8 W8A16 copy %s (%.1f MB)", tuple(q.shape), q.numel() / 1e6
        )
    return head


EntryClass = DFlash2Qwen3ForCausalLM""",
        "qwen3_dflash2.py THP UVA selector + draft body W8 + INT8 draft head",
    )
    touched.append(df_p)
    return touched


def patch_memory_and_prefill_helpers(out: Path) -> list[Path]:
    """Add VLLM_KV_NON_TORCH_RESERVE_MB and VLLM_ATTN_RES_2PASS=1."""
    touched = []
    # 1. extensible_kv_cache.py
    kv_p = out / "v1/worker/extensible_kv_cache.py"
    must_replace(
        kv_p,
        "KV_CACHE_NON_TORCH_RESERVE_BYTES = (2 if current_platform.is_rocm() else 1) << 29",
        'KV_CACHE_NON_TORCH_RESERVE_BYTES = (int(_os_kvm.environ["VLLM_KV_NON_TORCH_RESERVE_MB"]) << 20) '
        'if _os_kvm.environ.get("VLLM_KV_NON_TORCH_RESERVE_MB") else ((2 if current_platform.is_rocm() else 1) << 29)',
        "extensible_kv_cache.py VLLM_KV_NON_TORCH_RESERVE_MB",
    )
    touched.append(kv_p)

    # 2. attn_res.py 2-pass prefill kernel (already in base or apply diff)
    ar_p = out / "models/inkling2/nvidia/ops/attn_res.py"
    if "_attn_res_2pass_kernel" not in ar_p.read_text(encoding="utf-8"):
        diff_path = REF_LULAKIEN_INK / "diffs/attn_res.py.diff"
        res = subprocess.run(
            ["patch", "--batch", "--forward", str(ar_p), str(diff_path)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"attn_res.py 2-pass patch failed:\n{res.stdout}\n{res.stderr}")
        must_replace(
            ar_p,
            'os.environ.get("VLLM_ATTN_RES_2PASS", "1") == "1"',
            'os.environ.get("VLLM_ATTN_RES_2PASS", "0") == "1"',
            "attn_res.py VLLM_ATTN_RES_2PASS default opt-in",
        )
        touched.append(ar_p)
    else:
        print("  [OK] attn_res.py VLLM_ATTN_RES_2PASS (already in base)")
    return touched


def main() -> None:
    global REF_LULAKIEN_INK
    ap = argparse.ArgumentParser(
        description="Apply Inkling-2-Mini SM86 Wave 2 Turbo v2 patches on top of an inkling2-dflash2-vllm overlay."
    )
    ap.add_argument("--orig", required=True, help="Path to inkling2-dflash2-vllm base overlay directory")
    ap.add_argument("--out", required=True, help="Output directory for Inkling Turbo v2 overlay")
    ap.add_argument("--lulakien-repo", required=True, help="Path to cloned lulakien/inkling-2-mini-2x3090 repo")
    args = ap.parse_args()
    REF_LULAKIEN_INK = Path(args.lulakien_repo).resolve() / "patches"

    turbo_v1 = Path(__file__).resolve().parent / "apply_turbo_patches.py"
    print(f"[build-ink-v2] Running apply_turbo_patches.py ({args.orig} -> {args.out})...")
    subprocess.run(
        [sys.executable, str(turbo_v1), "--orig", args.orig, "--out", args.out],
        check=True,
    )
    out = Path(args.out)
    touched: list[Path] = []
    print("[v2-1/4] Applying vllm#70473 (short-conv same-step prefix hit fix)...")
    touched.extend(patch_pr70473(out))
    print("[v2-2/4] Fixing SM86 FP8 draft_lm_head (VLLM_DFLASH_LM_HEAD_QUANT=fp8)...")
    touched.extend(patch_sm86_fp8_lmhead(out))
    print("[v2-3/4] Adding w8dense INT8 attention/draft + THP UVA embed/selector offload...")
    touched.extend(patch_w8_and_thp_uva(out))
    print("[v2-4/4] Adding KV reserve override + VLLM_ATTN_RES_2PASS...")
    touched.extend(patch_memory_and_prefill_helpers(out))

    print(f"[compile] Syntax-checking {len(touched)} Wave 2 patched/added Python files...")
    for fp in touched:
        py_compile.compile(str(fp), doraise=True)
    print(f"[DONE] Inkling-2-Mini Turbo v2 overlay built and syntax-verified cleanly at {out}")


if __name__ == "__main__":
    main()

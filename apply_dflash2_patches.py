#!/usr/bin/env python3
"""Apply the 4 minimal upstream vLLM patches required for incoai/Inkling-2-Mini-DFlash2
on thinkingmachines/Inkling-2-Mini (and Apache 2.0 Inkling-2-Mini fine-tunes).

Works on any vLLM nightly v1 overlay (both vanilla vLLM nightly and overlays built
with TheInfamousJrod/inkling2-sm86-lossless-tuning). Uses fail-fast exact assertions
so upstream merges or refactors are surfaced immediately.

Patches applied:
  1. v1/worker/gpu/spec_decode/eagle/eagle3_utils.py
     Preserve dflash_config.target_layer_ids (5, 23, 41, 48) verbatim for inkling2 /
     inkling2_loop instead of applying vLLM's generic +1 layer-index shift.
  2. v1/worker/gpu/spec_decode/dflash/utils.py
     Initialize dflash_model.has_own_embed_tokens = False when absent before
     maybe_share_target_embed (fixes upstream bug where single-PP drafts omitting
     embed_tokens keep uninitialized embeddings -> 0% acceptance), and alias
     target_inner.embed_norm onto draft_inner when present.
  3. model_executor/models/qwen3_dflash.py
     Apply draft_inner.embed_norm inside DFlashQwen3Model.embed_input_ids when attached.
  4. model_executor/models/qwen3_dflash2.py
     Support selector_softcap_mode == "after_correction" (30.0 * tanh(scores / 30.0)
     applied after _score_edges) and pass org_vocab_size (200058 on Inkling-2-Mini)
     over the padded draft vocab_size (201024).

Usage:
  # Recommended: build an isolated patched overlay copy (leaves original untouched):
  python3 apply_dflash2_patches.py \
      --orig ~/.local/share/vllm-inkling2-lossless-opt \
      --out  ~/.local/share/vllm-inkling2-dflash2-opt

  # Or patch an existing overlay directory in-place:
  python3 apply_dflash2_patches.py --in-place ~/.local/share/vllm-inkling2-dflash2-opt
"""
import argparse
import pathlib
import py_compile
import shutil
import sys


def must_replace(path: pathlib.Path, old: str, new: str, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Expected file missing for [{label}]: {path}")
    txt = path.read_text(encoding="utf-8")
    if new in txt:
        print(f"  [already patched] {label} -> {path}")
        return
    count = txt.count(old)
    if count == 0:
        raise RuntimeError(
            f"Patch anchor not found in {path} for [{label}]. "
            f"Upstream vLLM may have changed or merged this fix.\nAnchor:\n{old[:240]}"
        )
    if count != 1:
        raise RuntimeError(f"Patch anchor matched {count} times in {path} for [{label}]")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print(f"  [patched] {label} -> {path}")


def apply_all(vllm_root: pathlib.Path) -> None:
    # Patch 1: eagle3_utils.py (preserve Inkling2 target_layer_ids without +1 offset)
    must_replace(
        vllm_root / "v1/worker/gpu/spec_decode/eagle/eagle3_utils.py",
        '''        if dflash_config and isinstance(dflash_config, dict):
            # Add 1 to convert DFlash's aux layer id semantics
            layer_ids = [i + 1 for i in (dflash_config.get("target_layer_ids") or [])]''',
        '''        if dflash_config and isinstance(dflash_config, dict):
            target_cfg = getattr(spec_config, "target_model_config", None)
            target_hf = getattr(target_cfg, "hf_config", None)
            target_mtype = getattr(target_hf, "model_type", None)
            raw_ids = dflash_config.get("target_layer_ids") or []
            if target_mtype in ("inkling2", "inkling2_loop"):
                layer_ids = list(raw_ids)
            else:
                layer_ids = [i + 1 for i in raw_ids]''',
        "1/4 eagle3_utils: preserve Inkling2 target_layer_ids",
    )

    # Patch 2: dflash/utils.py (fix missing has_own_embed_tokens + alias embed_norm)
    must_replace(
        vllm_root / "v1/worker/gpu/spec_decode/dflash/utils.py",
        '''    maybe_share_target_embed(dflash_model, draft_inner, target_inner)''',
        '''    # Ensure maybe_share_target_embed does not short-circuit on single-PP drafts
    # that omit embed_tokens from their checkpoint (process_eagle_weight only sets
    # has_own_embed_tokens when embed_tokens IS present in the draft checkpoint).
    if not hasattr(dflash_model, "has_own_embed_tokens"):
        dflash_model.has_own_embed_tokens = False
    maybe_share_target_embed(dflash_model, draft_inner, target_inner)
    # Inkling2 applies target_inner.embed_norm after embed_tokens (same as Inkling2 DSpark).
    if hasattr(target_inner, "embed_norm") and not getattr(dflash_model, "has_own_embed_tokens", False):
        draft_inner.embed_norm = target_inner.embed_norm''',
        "2/4 dflash/utils: share target embed_tokens + alias embed_norm",
    )

    # Patch 3: qwen3_dflash.py (apply embed_norm inside embed_input_ids)
    must_replace(
        vllm_root / "model_executor/models/qwen3_dflash.py",
        '''    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed_tokens(input_ids)
        if self.has_separate_mask_embedding and self.mask_token_id is not None:
            # Replace masked slots with the dedicated mask embedding.
            is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
            embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
        return embeds''',
        '''    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed_tokens(input_ids)
        embed_norm = getattr(self, "embed_norm", None)
        if embed_norm is not None:
            embeds = embed_norm(embeds)
        if self.has_separate_mask_embedding and self.mask_token_id is not None:
            # Replace masked slots with the dedicated mask embedding.
            is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
            embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
        return embeds''',
        "3/4 qwen3_dflash: apply embed_norm in embed_input_ids",
    )

    # Patch 4a & 4b: qwen3_dflash2.py (after_correction softcap + org_vocab_size)
    qd2 = vllm_root / "model_executor/models/qwen3_dflash2.py"
    must_replace(
        qd2,
        '''    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )''',
        '''    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        scores = _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )
        post_cap = getattr(self, "post_softcap", None)
        if post_cap is not None and post_cap > 0:
            scores = post_cap * torch.tanh(scores / post_cap)
        return scores''',
        "4a/4 qwen3_dflash2: post-correction logit softcapping",
    )
    must_replace(
        qd2,
        '''        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        # Candidates index the selector codebooks, which have the draft's
        # vocabulary; the target's vocabulary can be larger.
        self.candidate_logits_processor = LogitsProcessor(
            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )''',
        '''        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        softcap_mode = draft_config.get("selector_softcap_mode", "before_correction")
        pre_softcap = softcap if (softcap > 0 and softcap_mode == "before_correction") else None
        if softcap > 0 and softcap_mode == "after_correction":
            self.model.candidate_selector.post_softcap = softcap
        # Respect target org_vocab_size (200058 on Inkling2) over padded vocab (201024).
        org_vocab = min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size)
        self.candidate_logits_processor = LogitsProcessor(
            self.config.vocab_size,
            org_vocab_size=org_vocab,
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=pre_softcap,
        )''',
        "4b/4 qwen3_dflash2: selector_softcap_mode + org_vocab_size",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply Inkling-2-Mini DFlash2 patches to a vLLM overlay.")
    ap.add_argument("--orig", type=pathlib.Path, help="Source vLLM package directory (copied to --out)")
    ap.add_argument("--out", type=pathlib.Path, help="Destination directory for the patched vLLM overlay")
    ap.add_argument("--in-place", type=pathlib.Path, help="Patch an existing vLLM package directory in place")
    args = ap.parse_args()

    if args.in_place:
        target = args.in_place.expanduser().resolve()
    else:
        if not args.orig or not args.out:
            ap.error("Specify either --in-place DIR or both --orig SRC and --out DST")
        src = args.orig.expanduser().resolve()
        target = args.out.expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"--orig not found: {src}")
        if target.exists():
            shutil.rmtree(target)
        print(f"Copying {src} -> {target} ...")
        shutil.copytree(src, target)

    print(f"Applying 4 Inkling-2-Mini DFlash2 patches in {target}:")
    apply_all(target)
    print("\nAll 4 patches applied and byte-compiled cleanly.")
    print("Remember to launch vLLM with:")
    print("  --compilation-config.mode=0 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY")
    print('  --speculative-config \'{"method":"dflash","model":"incoai/Inkling-2-Mini-DFlash2","num_speculative_tokens":7}\'')
    return 0


if __name__ == "__main__":
    sys.exit(main())

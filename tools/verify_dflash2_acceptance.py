#!/usr/bin/env python3
"""Quick 15-second verifier for Inkling-2-Mini + DFlash2 speculative acceptance.

Sends a greedy (temp=0) coding prompt and a sampled (temp=1.0) reasoning prompt,
scrapes Prometheus /metrics before and after, and reports exact acceptance rate,
mean accepted length (tokens per forward pass), and per-position acceptance.

Healthy Inkling-2-Mini + DFlash2 (k=7) typically yields ~4.2 to 5.2 tok/pass
at temp=0 (~45% to 60% draft acceptance). A value near 1.00 tok/pass (0% accept)
indicates unpatched embeddings or torch.compile miscompilation (missing
--compilation-config.mode=0).
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request


def scrape_metrics(base_url: str, headers: dict) -> dict:
    url = base_url.rstrip("/") + "/metrics"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        txt = resp.read().decode("utf-8", errors="replace")

    out = {"drafts": 0.0, "draft_tokens": 0.0, "accepted": 0.0, "per_pos": {}}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^vllm:spec_decode_num_drafts_total\{[^}]*\}\s+([0-9.eE+-]+)", line)
        if m:
            out["drafts"] += float(m.group(1))
        m = re.match(r"^vllm:spec_decode_num_draft_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)", line)
        if m:
            out["draft_tokens"] += float(m.group(1))
        m = re.match(r"^vllm:spec_decode_num_accepted_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)", line)
        if m:
            out["accepted"] += float(m.group(1))
        m = re.match(r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)', line)
        if m:
            pos = int(m.group(1))
            out["per_pos"][pos] = out["per_pos"].get(pos, 0.0) + float(m.group(2))
    return out


def run_probe(base_url: str, model: str, headers: dict, label: str, prompt: str, temp: float, max_tokens: int) -> dict:
    m0 = scrape_metrics(base_url, headers)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={**headers, "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    m1 = scrape_metrics(base_url, headers)

    comp = int((data.get("usage") or {}).get("completion_tokens") or 0)
    drafts = max(0.0, m1["drafts"] - m0["drafts"])
    dtoks = max(0.0, m1["draft_tokens"] - m0["draft_tokens"])
    acc = max(0.0, m1["accepted"] - m0["accepted"])
    acc_rate = (acc / dtoks) if dtoks > 0 else 0.0
    tok_per_pass = (1.0 + acc / drafts) if drafts > 0 else 1.0
    per_pos = {
        pos: round((m1["per_pos"].get(pos, 0.0) - m0["per_pos"].get(pos, 0.0)) / drafts, 3)
        for pos in sorted(m1["per_pos"])
    } if drafts > 0 else {}

    print(
        f"[{label} temp={temp}] {comp} tok in {dt:.2f}s ({comp/dt:.1f} tok/s e2e) | "
        f"accept={acc:.0f}/{dtoks:.0f} ({100*acc_rate:.1f}%) | "
        f"mean_accept_len={tok_per_pass:.2f} tok/pass"
    )
    if per_pos:
        print("  per-position acceptance:", " ".join(f"p{k}={v:.3f}" for k, v in per_pos.items()))
    return {"tok_per_pass": tok_per_pass, "accept_rate": acc_rate, "comp_tokens": comp}


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Inkling-2-Mini + DFlash2 speculative acceptance.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--api-key-env", default="VLLM_API_KEY", help="Env var holding optional Bearer token")
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    headers = {}
    api_key = os.environ.get(args.api_key_env, "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    r0 = run_probe(
        args.base_url, args.model, headers, "greedy-code",
        "Write a clean Python implementation of an LRU cache with O(1) get and put using a doubly linked list and dict, plus unit tests.",
        temp=0.0, max_tokens=args.max_tokens,
    )
    r1 = run_probe(
        args.base_url, args.model, headers, "sampled-reason",
        "A store sells apples for $1.25 and pears for $1.80. If someone spends $20.15 on 13 pieces of fruit, how many of each did they buy? Show brief steps.",
        temp=1.0, max_tokens=args.max_tokens,
    )

    if r0["tok_per_pass"] < 2.0:
        print("\nFAIL: DFlash2 acceptance is near 0%. Verify patches 1-4 and --compilation-config.mode=0!", file=sys.stderr)
        return 1
    print("\nPASS: DFlash2 speculative decoding is active and healthy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

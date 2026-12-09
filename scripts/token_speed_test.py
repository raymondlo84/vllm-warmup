#!/usr/bin/env python3
"""Token/s test for any OpenAI-compatible LLM server.

Measures two things via streaming:
  - Prefill (prompt processing): tokens/sec while ingesting a long prompt
  - Decode  (generation):        tokens/sec while generating a long completion

Stdlib only. Run this AFTER a warmup to get clean steady-state numbers.

Usage:
  python3 token_speed_test.py [--base-url URL] [--model MODEL]
                              [--prefill-runs N] [--decode-runs N]
                              [--prompt-tokens N] [--gen-tokens N]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request

FILLER = (
    "The quick brown fox jumps over the lazy dog while the sun sets "
    "behind distant mountains and the river flows steadily toward the sea. "
)


def _post(url: str, payload: dict, timeout: float = 600.0):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _get_model(base_url: str) -> str | None:
    try:
        with _get_json(base_url) as r:
            data = json.loads(r.read().decode())
        models = data.get("data") or data.get("models") or []
        if models:
            m = models[0]
            return m.get("id") or m.get("name")
    except Exception:
        pass
    return None


def _get_json(base_url: str):
    return urllib.request.urlopen(f"{base_url}/v1/models", timeout=10)


def stream_request(base_url: str, model: str, prompt: str, max_tokens: int):
    """Send a streaming chat request. Returns (ttft_s, total_s, completion_tokens, prompt_tokens)."""
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    completion_tokens = 0
    prompt_tokens = 0
    chunks = 0
    with _post(url, payload) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", 0) or 0
                completion_tokens = usage.get("completion_tokens", 0) or 0
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                # Count BOTH content and reasoning_content — reasoning models
                # stream thinking tokens first; first token of either = TTFT.
                text = delta.get("content") or delta.get("reasoning_content")
                if text:
                    chunks += 1
                    if ttft is None:
                        ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total  # no streaming content seen; degrade gracefully
    # Fallback token count if server omits usage in stream chunks
    if completion_tokens == 0 and chunks > 0:
        completion_tokens = chunks  # ~1 token per chunk (approximate)
    return ttft, total, completion_tokens, prompt_tokens, chunks


def stats(vals: list[float]) -> dict:
    return {
        "avg": statistics.fmean(vals),
        "min": min(vals),
        "max": max(vals),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Token/s test (prefill + decode)")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default=None, help="Model name (default: auto-detect)")
    ap.add_argument("--prefill-runs", type=int, default=2)
    ap.add_argument("--decode-runs", type=int, default=3)
    ap.add_argument("--prompt-tokens", type=int, default=2000,
                    help="Approx target prompt length for prefill test")
    ap.add_argument("--gen-tokens", type=int, default=512,
                    help="Completion length for decode test")
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    model = args.model or _get_model(base_url)
    if not model:
        print("ERROR: could not detect model; pass --model", file=sys.stderr)
        return 1

    # ~4 chars/token heuristic to build a long prompt.
    # A unique nonce is prepended PER RUN (see loop below) so repeated
    # prefill runs don't hit the server's KV/prompt cache (a cache hit
    # gives a fake ~60k tok/s number).
    filler_reps = max(1, args.prompt_tokens // 20)

    print(f"Token/s Test")
    print(f"  Server: {base_url}")
    print(f"  Model:  {model}")
    print(f"  Prefill target ~{args.prompt_tokens} tok | Decode target {args.gen_tokens} tok")
    print()

    results: dict = {"server": base_url, "model": model, "prefill": [], "decode": []}

    # --- Prefill test: long prompt, 1 token out ---
    print(f"[1/2] Prefill ({args.prefill_runs} runs, long prompt -> 1 token)")
    prefill_tps = []
    import os
    for i in range(args.prefill_runs):
        nonce = os.urandom(8).hex()  # unique per run -> no KV cache hits
        long_prompt = (f"[{nonce}] Answer in one short sentence. " + FILLER * filler_reps +
                       "\n\nQuestion: What color is the sky?")
        ttft, total, ct, pt, chunks = stream_request(
            base_url, model, long_prompt, max_tokens=1)
        if pt > 0 and ttft > 0:
            tps = pt / ttft
        else:
            tps = 0.0
        prefill_tps.append(tps)
        print(f"  prefill run {i+1}/{args.prefill_runs}: "
              f"{pt} prompt tok, TTFT {ttft*1000:.0f}ms -> {tps:.1f} tok/s prefill")
    results["prefill"] = prefill_tps

    # --- Decode test: short prompt, long generation ---
    print(f"\n[2/2] Decode ({args.decode_runs} runs, short prompt -> {args.gen_tokens} tokens)")
    decode_tps = []
    for i in range(args.decode_runs):
        ttft, total, ct, pt, chunks = stream_request(
            base_url, model, "Write a long detailed essay about the history of computing.",
            max_tokens=args.gen_tokens)
        gen_time = total - ttft
        if ct > 1 and gen_time > 0:
            tps = (ct - 1) / gen_time  # first token attributed to prefill
        else:
            tps = 0.0
        decode_tps.append(tps)
        print(f"  decode run {i+1}/{args.decode_runs}: "
              f"{ct} tok in {total:.2f}s (TTFT {ttft*1000:.0f}ms, gen {gen_time:.2f}s) "
              f"-> {tps:.1f} tok/s")
    results["decode"] = decode_tps

    # --- Summary ---
    print("\n" + "=" * 64)
    print("TOKEN/S SUMMARY")
    if prefill_tps:
        s = stats(prefill_tps)
        print(f"  Prefill : avg {s['avg']:.1f} tok/s  (min {s['min']:.1f}, max {s['max']:.1f})")
    if decode_tps:
        s = stats(decode_tps)
        print(f"  Decode  : avg {s['avg']:.1f} tok/s  (min {s['min']:.1f}, max {s['max']:.1f})")
    print("=" * 64)

    results["prefill_stats"] = stats(prefill_tps) if prefill_tps else None
    results["decode_stats"] = stats(decode_tps) if decode_tps else None
    results["timestamp"] = time.strftime("%Y%m%d_%H%M%S")
    out_path = f"token_speed_{results['timestamp']}.json"
    try:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved → {out_path}")
    except OSError as exc:
        print(f"  WARNING: could not save JSON: {exc}", file=sys.stderr)

    # Fail loudly if we measured nothing
    if not any(t > 0 for t in prefill_tps + decode_tps):
        print("ERROR: no throughput measured", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
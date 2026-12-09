---
name: vllm-warmup
description: Warm up & benchmark OpenAI-compatible LLM servers (10 phases + tok/s test).
version: 3.1.0
author: Raymond Lo (raymondlo84), Hermes Agent, OpenClaw
license: MIT
platforms: [linux, macos, windows]
metadata:
  openclaw:
    skillDir: ~/.openclaw/skills/vllm-warmup
    discoverable: true
    scripts: [scripts/vllm_warmup_v3.py, scripts/token_speed_test.py]
---

# LLM Server Warmup v3

Comprehensive warmup and benchmark for any server exposing an OpenAI-compatible API. Exercises prefill/decode paths, streaming latency, concurrent batching, sampling, and KV cache behavior. 10 phases (~20s of requests), zero pip dependencies.

## When to Use

- After restarting an inference server — prime all request paths before production traffic
- Before benchmarking — skip cold-start skew with a preflight warmup
- After model updates — re-prime kernels and caches
- When diagnosing latency regressions — compare phase-by-phase stats over time
- Don't use for: production load testing (not a stress test; use a dedicated benchmark tool instead)

## Prerequisites

- OpenAI-compatible LLM server running and reachable (default `http://localhost:8000`)
- Python 3.11+ (stdlib only — `urllib`, `concurrent.futures`, no pip deps)

## How to Run

### Full warmup (all 10 phases, ~20s)

```bash
python3 scripts/vllm_warmup_v3.py
```

### Dry run (preview, no network calls)

```bash
python3 scripts/vllm_warmup_v3.py --dry-run
```

### Single phase

```bash
python3 scripts/vllm_warmup_v3.py --phase 6
```

### Remote server

```bash
python3 scripts/vllm_warmup_v3.py --base-url http://remote:8000
```

## Phases

| # | Phase | What it exercises | Runs |
|---|---|---|---|
| 1 | Triton JIT Warmup | Kernel compilation (minimal prefill→decode) | 3 |
| 2 | CUDA Graph Prefill | Prefill shapes (64→4096 tokens) | 6 |
| 3 | CUDA Graph Decode | Decode shapes (32→512 tokens) | 4 |
| 4 | Streaming TTFT | Time-to-first-token measurement | 4 |
| 5 | Chat API | Multi-turn + reasoning paths | 4 |
| 6 | Concurrent Batch Scheduler | Ramp 2→4→8→16 concurrent | 30 |
| 7 | Chat Streaming | Realistic multi-turn with streaming | 3 |
| 8 | Sampling | Temperature × top-p grid (5×2) | 10 |
| 9 | CUDA Graph Verify | Pre- vs post-capture comparison | 2 |
| 10 | KV Cache Reuse | Repeated identical prompts | 3 |

**Total: 69 requests in ~20s**

Phase labels reference GPU-inference internals (CUDA graphs, JIT kernels); on any backend they simply exercise the corresponding request shapes.

## Output

Prints per-request timing + a summary table (N, avg, p50, p99, TPS). Saves:

- `results/YYYYMMDD_HHMMSS/warmup_report.json` — structured JSON with all data
- `results/YYYYMMDD_HHMMSS/warmup_log.txt` — human-readable log

Each run gets a new timestamped folder. Results are gitignored.

## Token/s Test (ALWAYS run at the end)

After every warmup, run the token/s test and report prefill + decode tok/s:

```bash
python3 scripts/token_speed_test.py --base-url URL [--model MODEL]
```

- **Prefill**: long prompt (~2000 tok) → 1 token; measures prompt-processing tok/s from TTFT
- **Decode**: short prompt → 512 tokens; measures generation tok/s (first token excluded, attributed to prefill)
- Defaults: 2 prefill runs, 3 decode runs; saves `token_speed_<timestamp>.json`
- Works against any OpenAI-compatible server

## Quick Reference

```bash
python3 scripts/vllm_warmup_v3.py               # all phases
python3 scripts/vllm_warmup_v3.py --dry-run     # preview only
python3 scripts/vllm_warmup_v3.py --phase 6     # batch scheduler only
python3 scripts/vllm_warmup_v3.py --base-url URL  # remote server
python3 scripts/vllm_warmup_v3.py --model MODEL  # override model name
python3 scripts/token_speed_test.py --base-url URL  # prefill + decode tok/s
```

## Pitfalls

- **Streaming TTFT shows 0 completion_tokens on some servers** — the tokenizer counts from `text`/`reasoning` chunks, but some servers omit these. TTFT timing is still accurate.
- **Batch scheduler latency spikes at higher concurrency** — expected. The warmup exposes where the scheduler stalls. Use this data to tune concurrency limits in production.
- **CUDA Graph verify (phase 9) may show slower "post" time** — GPU memory pressure from earlier phases can cause this. Run in isolation (`--phase 9`) if you need clean numbers.
- **KV cache reuse (phase 10) measures warm vs warm, not cold vs warm** — the KV cache stays allocated between runs. The metric shows consistency, not cold-start cost.
- **Reasoning models stream `reasoning_content` before `content`** — TTFT measurement must watch both delta channels or it lands after the thinking phase (token_speed_test.py handles this).
- **Repeated identical prompts hit the server prompt/KV cache** — prefill speed tests get fake inflated numbers. token_speed_test.py prepends a unique nonce per run.

## Verification

1. Script exits with code 0 and prints `TOTAL: 69 runs` in the summary
2. `results/` contains a new timestamped folder with `warmup_report.json` and `warmup_log.txt`
3. All phases show `N > 0` in the summary table (no silent failures)
4. No `ERROR:` lines in the per-request output
5. `token_speed_test.py` exits 0 and reports nonzero prefill + decode tok/s
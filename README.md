# LLM Server Warmup & Benchmark

Comprehensive warmup and benchmark for any OpenAI-compatible LLM server. 10 phases covering prefill/decode shapes, streaming latency, batch scheduling, and KV cache behavior. Zero pip dependencies.

## Quick Start

```bash
# Run all 10 phases (~20s)
python3 scripts/vllm_warmup_v3.py

# Dry run — preview without network calls
python3 scripts/vllm_warmup_v3.py --dry-run

# Single phase
python3 scripts/vllm_warmup_v3.py --phase 6

# Remote server
python3 scripts/vllm_warmup_v3.py --base-url http://remote:8000

# Token/s test (prefill + decode throughput) — run after warmup
python3 scripts/token_speed_test.py --base-url http://remote:8000
```

## What It Does

The warmup script runs **10 phases** (69 requests total) to exhaustively prime an inference server:

| # | Phase | Exercises |
|---|---|---|
| 1 | Triton JIT Warmup | Kernel compilation |
| 2 | CUDA Graph Prefill | Prefill shapes (64→4096 tokens) |
| 3 | CUDA Graph Decode | Decode shapes (32→512 tokens) |
| 4 | Streaming TTFT | Time-to-first-token measurement |
| 5 | Chat API | Multi-turn + reasoning paths |
| 6 | Concurrent Batch Scheduler | Ramp 2→4→8→16 concurrent |
| 7 | Chat Streaming | Realistic multi-turn streaming |
| 8 | Sampling | Temperature × top-p grid |
| 9 | CUDA Graph Verify | Pre- vs post-capture comparison |
| 10 | KV Cache Reuse | Repeated identical prompts |

Phase labels reference GPU-inference internals (CUDA graphs, JIT kernels); on any backend they simply exercise the corresponding request shapes.

## Output Example

```
================================================================================
  TOTAL: 69 runs  |  19.5s  |  nvidia/Qwen3.6-35B-A3B-NVFP4
================================================================================
  Phase                                  N     Avg ms     P50 ms     P99 ms      TPS
  ------------------------------------  ---   --------   --------   --------   ------
  1. Triton JIT Warmup                    3       82.3       87.2       87.3     49.0
  2. CUDA Graph Prefill (lengths)         6      203.0      232.8      265.6     43.1
  3. CUDA Graph Decode (lengths)          4     1489.8     1453.2     3273.8    146.7
  4. Streaming TTFT (lengths)             4      514.5      559.0      561.1     38.2
  5. Chat API (multi-turn + reasoning)    4      345.9      389.4      429.4     97.6
  6. Concurrent Batch Scheduler          30      515.2      547.5     1029.4     41.2
  7. Chat Streaming (realistic)           3      555.6      562.9      608.5     37.5
  8. Sampling (temp/top-p variation)     10      263.6      253.8      338.5    123.1
  9. CUDA Graph Warmup → Verify           2      254.2      264.7      264.7    125.0
  10. KV Cache Reuse                      3      395.9      399.5      404.5    164.5
================================================================================
```

## Token/s Test

Companion script measures steady-state throughput — run it after every warmup:

```bash
python3 scripts/token_speed_test.py --base-url http://localhost:8000
```

- **Prefill**: ~2000-token prompt → 1 token; prompt-processing tok/s measured from TTFT
- **Decode**: short prompt → 512 tokens; generation tok/s (first token excluded, attributed to prefill)
- Defaults: 2 prefill runs, 3 decode runs; saves `token_speed_<timestamp>.json`
- A unique nonce per prefill run avoids KV-cache hits inflating the numbers
- Reasoning-model safe: tracks both `content` and `reasoning_content` stream deltas

## Requirements

- Python 3.11+ (stdlib only, no pip dependencies)
- OpenAI-compatible LLM server running (default: `http://localhost:8000`)

## Output Storage

Each run saves timestamped results to `results/YYYYMMDD_HHMMSS/`:

- `warmup_report.json` — structured JSON (loadable by scripts)
- `warmup_log.txt` — human-readable log

The `results/` directory is gitignored.

## OpenClaw Installation

Add as an installed skill for automatic discovery by the coordinator:

```bash
# Clone and install in one shot
mkdir -p ~/.openclaw/skills/vllm-warmup
curl -sL https://github.com/raymondlo84/vllm-warmup/archive/refs/heads/main.tar.gz | tar xz -C /tmp --strip-components=1
cp /tmp/vllm-warmup/SKILL.md /tmp/vllm-warmup/scripts/*.py ~/.openclaw/skills/vllm-warmup/
rm -rf /tmp/vllm-warmup
```

Once installed, `skills_read "vllm-warmup"` surfaces the full doc and the scripts are
reachable via `python3 scripts/vllm_warmup_v3.py` / `python3 scripts/token_speed_test.py`
from the skill directory.

## Hermes Installation

```bash
mkdir -p ~/.hermes/skills/vllm-warmup
curl -sL https://github.com/raymondlo84/vllm-warmup/archive/refs/heads/main.tar.gz | tar xz -C /tmp --strip-components=1
cp /tmp/vllm-warmup/SKILL.md /tmp/vllm-warmup/scripts/*.py ~/.hermes/skills/vllm-warmup/
rm -rf /tmp/vllm-warmup
```

## License

MIT
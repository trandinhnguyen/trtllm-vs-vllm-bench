# Throughput tuning: Qwen3-0.6B FP8 on RTX 4060 Ti (WSL2), TensorRT-LLM 1.3.0

Benchmark: `bench/client.sh` (random IDs, range ratio 0.1, `--ignore-eos`, 4× concurrency in requests).
Each config served `models/qwen3-0.6b-fp8` with `trtllm-serve --config <dir>/config.yaml` (baseline: no config).
Windows GPU memory was sampled every ~5 s during the benchmark (idle: 1,146 MiB dedicated, 138 MiB shared).

## Output throughput (tok/s)

| Config | 1k/1k c16 | 1k/1k c32 | 32k/1k c2 | KV cache (tokens) | Peak shared mem |
|---|---|---|---|---|---|
| baseline: defaults (+ chunked prefill for 32k) | 1,200 | 1,503 | 73.5 | 89,984 | ~1.6 GB (observed) |
| **t1_memory: KV 0.75, max_batch_size 64, chunked prefill** | **1,458** | **1,978** | **72.9** | 76,768 | 295 MiB |
| t2_stream: t1 + stream_interval 8 | 1,454 | 1,977 | 72.6 | 76,768 | 279 MiB |
| t3_kv065: t1 with KV 0.65 | 1,462 | 1,887 | 26.5 | 66,528 | 289 MiB |
| t4_flashinfer: t1 + attn_backend FLASHINFER | 1,521 | 1,835 | 64.5 | 64,352 | 777 MiB |

Recommended: **t1** (`t1_memory/config.yaml`): +22% at c16, +32% at c32, same at 32k.

## What each test showed

- **Baseline spilled VRAM into Windows shared memory** (system RAM over PCIe). The default
  `free_gpu_memory_fraction: 0.9` plus `max_batch_size: 2048` asks for more than the 8 GB card has
  next to the Windows desktop. Fixing that (t1) is almost the entire gain.
- **CPU/HTTP overhead is not the bottleneck** (t2): streaming 8 tokens per message changed nothing.
  The GPU is memory-bandwidth bound: at c32 each step reads ~2.7 GB of KV + 0.75 GB of weights.
- **The KV cache must hold concurrency × (input + output)** with the default
  GUARANTEED_NO_EVICT scheduler, or requests queue (t3): c32 × ~2.1k = ~68k tokens; 2 × ~36k = ~72k.
  0.65 is too small for both; 0.75 fits both.
- **FlashInfer** (t4) is +4% at c16 and decodes long contexts much faster (TPOT 11.9 ms vs 23 ms at
  32k), but it uses more memory: smaller KV cache (64k tokens, so c32 and the two 32k requests queue)
  and 777 MiB of spill.

## Ideas not yet tried

- FlashInfer with enough KV room: lower `max_batch_size` / `max_num_tokens` to cut its workspace,
  or `capacity_scheduler_policy: MAX_UTILIZATION` so requests don't reserve their full length up front.
  Its long-context decode speed could make it the best choice for the 32k scenario.
- KV fraction 0.8 with t1 (check that shared memory stays near idle).
- `max_num_tokens: 16384` for faster 32k prefill (TTFT), if memory allows.

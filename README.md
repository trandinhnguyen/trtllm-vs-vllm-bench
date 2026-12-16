# TensorRT-LLM vs vLLM on a single 8 GB GPU

Scripts, configs and raw results behind the blog post
[TensorRT-LLM: How It Works, and How It Compares with vLLM](https://trandinhnguyen.github.io/posts/tensorrt-llm-vs-vllm/).

Both engines serve **the same FP8 checkpoint** with **the same limits** (64 sequences, 8,192 tokens per
step, chunked prefill, an FP8 KV cache of the same size in tokens) and are measured by **the same
client**. Every scenario runs 3 times with different random prompts; the summary reports the mean.

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 4060 Ti 8 GB (Ada, SM89), Windows + WSL2 + Docker Desktop |
| TensorRT-LLM | 1.3.0, `nvcr.io/nvidia/tensorrt-llm/release:1.3.0` (PyTorch backend) |
| vLLM | 0.35.0, `vllm/vllm-openai:v0.35.0` |
| Models | Qwen3-0.6B and Qwen3-1.7B, FP8 weights + FP8 KV cache, quantized with NVIDIA Model Optimizer 0.46 |
| Client | `tensorrt_llm.serve.scripts.benchmark_serving` (`bench/client.sh`): random-token prompts, `--ignore-eos`, streaming, 4 × concurrency requests per run |

## Layout

```
quantize/quantize.sh      HF model -> FP8 checkpoint in models/ (Model Optimizer hf_ptq.py)
bench/run.sh              serve one model with one engine, warm up, run scenarios, stop
bench/run_all.sh          the full comparison (both models, both engines, block-reuse control)
bench/run_attention.sh    follow-up: TRT-LLM attention variants on 32k prompts
bench/compare.py          compact TRT-LLM vs vLLM table with differences
bench/client.sh           the benchmark client: "isl osl concurrency [shared_prefix_len]"
bench/summarize.py        mean (min-max) of the repeated runs -> results/bench/SUMMARY.md
bench/configs/            TensorRT-LLM server configs (tuned preset t1, and t1 without block reuse)
tuning/                   how preset t1 was found: defaults vs 4 variants, Qwen3-0.6B
results/bench/            raw results: one JSON per run, server logs, GPU memory samples
```

## Reproduce

```bash
docker pull nvcr.io/nvidia/tensorrt-llm/release:1.3.0
docker pull vllm/vllm-openai:v0.35.0
bash quantize/quantize.sh Qwen/Qwen3-0.6B qwen3-0.6b-fp8
bash quantize/quantize.sh Qwen/Qwen3-1.7B qwen3-1.7b-fp8
bash bench/run_all.sh          # about 2 hours on an RTX 4060 Ti
bash bench/run_attention.sh    # about 40 minutes
python3 bench/summarize.py
```

`bench/run.sh` samples Windows GPU memory through `powershell.exe` (to catch spills into shared
memory); on native Linux the memory peaks just read 0 and everything else works.

## Settings

TensorRT-LLM preset `t1` (`bench/configs/trtllm_t1.yaml`):

```yaml
enable_chunked_prefill: true
max_batch_size: 64
kv_cache_config:
  free_gpu_memory_fraction: 0.75
```

vLLM, matched to it (`KV_TOKENS` = the KV cache size TensorRT-LLM allocated):

```bash
vllm serve models/<model> --max-num-seqs 64 --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --kv-cache-dtype fp8 --kv-cache-memory-bytes $((KV_TOKENS * BYTES_PER_TOKEN)) --gpu-memory-utilization 0.80
```

FP8 KV bytes per token = layers × KV heads × head dim × 2 (K and V) = 57,344 for both Qwen3-0.6B and
Qwen3-1.7B. `--gpu-memory-utilization 0.80` only gets past vLLM's startup check (the Windows desktop
holds about 1.2 GB of the card); the KV cache size is set by `--kv-cache-memory-bytes`.

**Scenario sizing.** TensorRT-LLM's default scheduler (`GUARANTEED_NO_EVICT`) admits a request only
if the KV cache can hold its whole prompt and output. Every scenario is sized so that
concurrency × (prefix + 1.1 × (input + output)) fits, so both engines really run at the stated
concurrency. That is why the 1.7B model, with a smaller cache, uses 256/256 for c64 and one request
at a time for 32k prompts.

## Results

Mean of 3 runs per scenario. Full table with min–max spread, total throughput and TPOT:
[`results/bench/SUMMARY.md`](results/bench/SUMMARY.md). Charts and discussion: see the blog post.

| Model | Scenario (in/out, concurrency) | TensorRT-LLM tok/s | vLLM tok/s | vLLM vs TRT-LLM | Mean TTFT, TRT-LLM / vLLM |
|---|---|---|---|---|---|
| 0.6B | 1k/1k c16 | 1,537 | 1,559 | +1% | 95 / 121 ms |
| 0.6B | 1k/1k c32 | 1,943 | 1,861 | −4% | 160 / 206 ms |
| 0.6B | 512/512 c16 | 2,056 | 2,172 | +6% | 68 / 79 ms |
| 0.6B | 512/512 c32 | 2,856 | 2,671 | −6% | 103 / 125 ms |
| 0.6B | 512/512 c64 | 3,591 | 3,438 | −4% | 158 / 196 ms |
| 0.6B | 32k/1k c2 | 69.6 | 75.7 | +9% | 3.9 / 4.6 s |
| 0.6B | 256/256 c32 + 1,536 shared prefix | 2,388 | 2,804 | +17% | 100 / 107 ms |
| 1.7B | 1k/1k c16 | 999 | 1,015 | +2% | 199 / 230 ms |
| 1.7B | 512/512 c16 | 1,202 | 1,234 | +3% | 135 / 151 ms |
| 1.7B | 512/512 c32 | 1,857 | 1,813 | −2% | 199 / 233 ms |
| 1.7B | 256/256 c64 | 3,343 | 3,212 | −4% | 208 / 228 ms |
| 1.7B | 32k/1k c1 | 24.1 | 49.8 | +107% | 2.6 / 3.7 s |
| 1.7B | 256/256 c16 + 1,536 shared prefix | 1,088 | 1,200 | +10% | 101 / 111 ms |

**Controls (TensorRT-LLM only):**

- Block reuse off (`bench/configs/trtllm_t1_noreuse.yaml`), shared-prefix scenario: 1,405 tok/s and 281 ms TTFT
  on 0.6B (−41%), 734 tok/s and 345 ms on 1.7B (−32%).
- Long context (`bench/run_attention.sh`), 1.7B 32k/1k c1: `attn_backend: FLASHINFER` gives 51.0 tok/s
  (16.1 ms/token, vs 39.0 ms with the default backend), on par with vLLM's 49.8. The multi-block switches
  `trtllm-bench` uses for latency runs (`FORCE_MULTI_BLOCK_MODE=1 TRTLLM_MMHA_KERNEL_BLOCK_SIZE=256
  TRTLLM_ENABLE_PDL=1`) made it slower: 16.6 tok/s. FlashInfer's workspace shrinks the KV cache
  (57,664 → 41,344 tokens on 1.7B), so it is not in the default preset.

**Caveats:** one GPU under WSL2; random-token prompts (no accuracy measurement); vLLM runs FP8 attention
with an uncalibrated query scale of 1.0 because the checkpoint has none, which its log warns may affect
accuracy; 32k scenarios have only 4–8 requests per run and vary the most.

## License

MIT, see [LICENSE](LICENSE). The models (Qwen3) and the engine images (TensorRT-LLM, vLLM) keep their own licenses.

Baseline: `trtllm-serve models/qwen3-0.6b-fp8` with default settings. The 32k scenario needs
chunked prefill, so it ran with `--config chunked_prefill.yaml` (only `enable_chunked_prefill: true`).

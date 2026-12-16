#!/bin/bash
# Full comparison: for each model, TensorRT-LLM (preset t1), then vLLM with the same KV cache size,
# then TensorRT-LLM without KV block reuse on the shared-prefix scenario. 3 measured runs per scenario.
# Each scenario must fit in the KV cache: concurrency x (prefix + 1.1 x (isl + osl)) <= KV tokens,
# because TensorRT-LLM's default scheduler reserves a request's full length before admitting it.
cd "$(dirname "$0")/.."
export REPEATS=${REPEATS:-3}
run_model() {  # run_model <model> <min_kv_tokens> <prefix scenario> <scenarios...>
  local model=$1 min=$2 pfx=$3; shift 3
  ENGINE=trtllm NAME=trtllm CONFIG=bench/configs/trtllm_t1.yaml MODEL=$model MIN_KV_TOKENS=$min \
    bash bench/run.sh "$@" "$pfx" || return 1
  local kv; kv=$(grep -oE "kv_cache_tokens=[0-9]+" results/bench/$model/trtllm/server_info.txt | cut -d= -f2)
  ENGINE=vllm NAME=vllm KV_TOKENS=$kv MODEL=$model MIN_KV_TOKENS=$((kv - 64)) bash bench/run.sh "$@" "$pfx"
  ENGINE=trtllm NAME=trtllm_noreuse CONFIG=bench/configs/trtllm_t1_noreuse.yaml MODEL=$model MIN_KV_TOKENS=$min \
    bash bench/run.sh "$pfx"
}
# Qwen3-0.6B: largest need is 32k/1k at c2 = 2 x (36,045 + 1,126) = 74.3k tokens
run_model qwen3-0.6b-fp8 74400 "256 256 32 1536" \
  "1024 1024 16" "1024 1024 32" "512 512 16" "512 512 32" "512 512 64" "32768 1024 2"
# Qwen3-1.7B: smaller KV cache, so 32k runs one request at a time and c64 uses 256/256
run_model qwen3-1.7b-fp8 37200 "256 256 16 1536" \
  "1024 1024 16" "512 512 16" "512 512 32" "256 256 64" "32768 1024 1"
echo ALLDONE

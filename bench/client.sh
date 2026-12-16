#!/bin/bash
# Online serving benchmark against a running trtllm-serve.
# Scenarios: "input_len output_len concurrency [shared_prefix_len]"; pass your own as arguments, e.g.
#   bash bench/client.sh "32768 1024 2"
#   bash bench/client.sh "256 256 32 1536"   # every request starts with the same 1,536 tokens
# Prompts longer than max_num_tokens (default 8192) need enable_chunked_prefill: true on the server.
# Environment:
#   MODEL    checkpoint path, also the model name sent to the server (default: the 0.6B FP8 checkpoint)
#   REPEATS  measured runs per scenario (default 1). With >1, each run uses a different random
#            seed (so different prompts) and result files get a _r<N> suffix.
#   OUT      result directory
MODEL=${MODEL:-/workspace/work/models/qwen3-0.6b-fp8}
REPEATS=${REPEATS:-1}
OUT=${OUT:-/workspace/work/results/manual}
mkdir -p "$OUT"
scenarios=("$@")
[ ${#scenarios[@]} -eq 0 ] && scenarios=("1024 1024 16" "1024 1024 32" "32768 1024 2")
for scenario in "${scenarios[@]}"; do
    read -r isl osl c prefix <<< "$scenario"
    prefix=${prefix:-0}
    name=serve_fp8_isl${isl}_osl${osl}_c$c
    [ "$prefix" -gt 0 ] && name=${name}_prefix$prefix
    for r in $(seq 1 "$REPEATS"); do
        extra=(); suffix=""
        [ "$REPEATS" -gt 1 ] && { extra=(--seed "$r"); suffix=_r$r; }
        python -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model "$MODEL" --backend openai --endpoint /v1/completions \
        --dataset-name random --random-ids --random-input-len $isl --random-output-len $osl \
        --random-prefix-len $prefix "${extra[@]}" \
        --random-range-ratio 0.1 --num-prompts $((c*4)) --max-concurrency $c --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
        --save-result --result-dir "$OUT" --result-filename ${name}${suffix}.json
    done
done
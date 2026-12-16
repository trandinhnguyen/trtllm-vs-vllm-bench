#!/bin/bash
# Serve one model with one engine, warm up, run benchmark scenarios, stop the server.
# Run on the WSL host (needs docker; Windows GPU memory is sampled through powershell.exe).
#
#   ENGINE=trtllm CONFIG=bench/configs/trtllm_t1.yaml MODEL=qwen3-0.6b-fp8 NAME=trtllm \
#     REPEATS=3 MIN_KV_TOKENS=74400 bash bench/run.sh "1024 1024 16" "512 512 64" ...
#   ENGINE=vllm KV_TOKENS=76768 MODEL=qwen3-0.6b-fp8 NAME=vllm REPEATS=3 bash bench/run.sh ...
#   SERVER_ENV="FORCE_MULTI_BLOCK_MODE=1 TRTLLM_ENABLE_PDL=1" ...   extra environment for the server
#
# Scenarios use the bench/client.sh format: "isl osl concurrency [shared_prefix_len]".
# vLLM gets the same limits as the TensorRT-LLM preset: 64 sequences, 8192 tokens per step,
# chunked prefill, FP8 KV cache of exactly KV_TOKENS tokens.
set -u
W=$(cd "$(dirname "$0")/.." && pwd)
ENGINE=${ENGINE:?trtllm or vllm}; MODEL=${MODEL:?model dir under models/}; NAME=${NAME:-$ENGINE}
REPEATS=${REPEATS:-3}; MIN_KV_TOKENS=${MIN_KV_TOKENS:-0}
TRT_IMG=nvcr.io/nvidia/tensorrt-llm/release:1.3.0; VLLM_IMG=vllm/vllm-openai:v0.35.0
R=results/bench/$MODEL/$NAME; D=$W/$R; SRV=bench_server
mkdir -p "$D"; rm -f "$D"/.sampling "$D"/gpu_mem.log
printf '%s\n' "$@" > "$D/scenarios.txt"
M=/workspace/work/models/$MODEL
ENV_ARGS=(); for kv in ${SERVER_ENV:-}; do ENV_ARGS+=(-e "$kv"); done
echo "${SERVER_ENV:-}" > "$D/server_env.txt"

case $ENGINE in
  trtllm)
    CONFIG=${CONFIG:?trtllm needs CONFIG}; cp "$W/$CONFIG" "$D/server_config.yaml"
    docker run -d --name $SRV --gpus all --ipc=host -e TRTLLM_NO_USAGE_STATS=1 "${ENV_ARGS[@]}" -v "$W":/workspace/work $TRT_IMG \
      trtllm-serve $M --config /workspace/work/$CONFIG --host 0.0.0.0 --port 8000 >/dev/null ;;
  vllm)
    KV_TOKENS=${KV_TOKENS:?vllm needs KV_TOKENS}
    # FP8 KV bytes per token = layers x kv_heads x head_dim x 2 (K and V) x 1 byte
    PER_TOKEN=$(python3 -c "import json;c=json.load(open('$W/models/$MODEL/config.json'));print(c['num_hidden_layers']*c['num_key_value_heads']*c.get('head_dim',c['hidden_size']//c['num_attention_heads'])*2)")
    KV_BYTES=$((KV_TOKENS * PER_TOKEN))
    ARGS="--max-num-seqs 64 --max-num-batched-tokens 8192 --enable-chunked-prefill --kv-cache-dtype fp8 --kv-cache-memory-bytes $KV_BYTES --gpu-memory-utilization 0.80"
    echo "vllm serve $M $ARGS" > "$D/server_config.txt"
    docker run -d --name $SRV --gpus all --ipc=host -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 "${ENV_ARGS[@]}" -v "$W":/workspace/work $VLLM_IMG \
      --model $M $ARGS >/dev/null ;;
  *) echo "unknown ENGINE $ENGINE"; exit 1 ;;
esac
docker logs -f $SRV > "$D/serve.log" 2>&1 &
LOGPID=$!
cleanup() { rm -f "$D/.sampling"; docker stop -t 10 $SRV >/dev/null 2>&1; docker rm $SRV >/dev/null 2>&1; kill $LOGPID 2>/dev/null; }
trap cleanup EXIT

ok=0
for i in $(seq 1 200); do
  docker exec $SRV python3 -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health',timeout=2)" >/dev/null 2>&1 && { ok=1; break; }
  [ "$(docker inspect -f '{{.State.Running}}' $SRV 2>/dev/null)" = true ] || break
  sleep 3
done
[ $ok = 1 ] || { echo "SERVER FAILED"; grep -iE "error" "$D/serve.log" | tail -5 | cut -c1-250; exit 1; }
KV=$( { grep -oE "paged KV cache \(([0-9]+)\)" "$D/serve.log" | tail -1 | grep -oE "[0-9]+"; grep -oE "GPU KV cache size: [0-9,]+" "$D/serve.log" | tail -1 | grep -oE "[0-9,]+$" | tr -d ,; } | head -1)
echo "kv_cache_tokens=$KV" > "$D/server_info.txt"
echo "READY $ENGINE $MODEL kv_cache_tokens=$KV"
[ "${KV:-0}" -ge "$MIN_KV_TOKENS" ] || { echo "KV CACHE TOO SMALL: $KV < $MIN_KV_TOKENS"; exit 1; }

client() {  # client() <out_dir> <repeats> <scenario file>: bench/client.sh in the TRT-LLM image, on the server's network
  docker run --rm --name bench_client --gpus all --ipc=host --network container:$SRV -e TRTLLM_NO_USAGE_STATS=1 \
    -v "$W":/workspace/work $TRT_IMG bash -c "cd /workspace/work; mapfile -t S < $3; \
      MODEL=$M OUT=/workspace/work/$1 REPEATS=$2 timeout 10800 bash bench/client.sh \"\${S[@]}\"; \
      rc=\$?; chown -R 1000:1000 /workspace/work/results; exit \$rc"
}
echo "512 128 16" > "$D/warmup_scenario.txt"
client $R/warmup 1 $R/warmup_scenario.txt > "$D/warmup.log" 2>&1 || { echo "WARMUP FAILED"; tail -5 "$D/warmup.log"; exit 1; }

touch "$D/.sampling"
( while [ -f "$D/.sampling" ]; do   # Windows GPU memory of the busiest adapter: shared (spill) and dedicated, MiB
    timeout 20 powershell.exe -NoProfile -Command "\$d=(Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Sort-Object CookedValue -Descending | Select-Object -First 1; \$s=(Get-Counter (\"\GPU Adapter Memory(\" + \$d.InstanceName + \")\Shared Usage\")).CounterSamples[0]; '{0:N0} {1:N0}' -f (\$s.CookedValue/1MB),(\$d.CookedValue/1MB)" 2>/dev/null | tr -d '\r,' >> "$D/gpu_mem.log"
    sleep 3; done ) &
SAMPLER=$!
client $R $REPEATS $R/scenarios.txt > "$D/bench.log" 2>&1; rc=$?
rm -f "$D/.sampling"; wait $SAMPLER
awk '{if($1>ms)ms=$1; if($2>md)md=$2; n++} END{printf "peak_shared_mib=%d\npeak_dedicated_mib=%d\nmem_samples=%d\n", ms, md, n}' "$D/gpu_mem.log" | tee -a "$D/server_info.txt"
echo "BENCH EXIT=$rc server_errors=$(grep -ciE '^Traceback|out of memory' "$D/serve.log")"
exit $rc

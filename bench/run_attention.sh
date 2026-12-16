#!/bin/bash
# Follow-up: TensorRT-LLM's long-context decode at 1-2 concurrent requests.
# With the default attention kernel, one 32k request decodes at 39 ms/token on Qwen3-1.7B vs 16 ms on vLLM.
# trtllm-bench's latency mode sets these variables to split each sequence over several thread blocks;
# trtllm-serve does not. Also tried: the FlashInfer attention backend.
cd "$(dirname "$0")/.."
export REPEATS=${REPEATS:-3}
MB="FORCE_MULTI_BLOCK_MODE=1 TRTLLM_MMHA_KERNEL_BLOCK_SIZE=256 TRTLLM_ENABLE_PDL=1"
SERVER_ENV="$MB" ENGINE=trtllm NAME=trtllm_multiblock CONFIG=bench/configs/trtllm_t1.yaml MODEL=qwen3-1.7b-fp8 \
  MIN_KV_TOKENS=37200 bash bench/run.sh "32768 1024 1" "1024 1024 16"
ENGINE=trtllm NAME=trtllm_flashinfer CONFIG=bench/configs/trtllm_t1_flashinfer.yaml MODEL=qwen3-1.7b-fp8 \
  MIN_KV_TOKENS=37200 bash bench/run.sh "32768 1024 1" "1024 1024 16"
SERVER_ENV="$MB" ENGINE=trtllm NAME=trtllm_multiblock CONFIG=bench/configs/trtllm_t1.yaml MODEL=qwen3-0.6b-fp8 \
  MIN_KV_TOKENS=74400 bash bench/run.sh "32768 1024 2"
echo ALLDONE

#!/bin/bash
# Quantize a Hugging Face model to FP8 weights + FP8 KV cache with NVIDIA Model Optimizer.
# Run on the host (needs docker and an NVIDIA GPU):
#   bash quantize/quantize.sh Qwen/Qwen3-0.6B qwen3-0.6b-fp8
#   bash quantize/quantize.sh Qwen/Qwen3-1.7B qwen3-1.7b-fp8
# The checkpoint is written to models/<name>. Both TensorRT-LLM and vLLM load it as is.
set -eu
HF_MODEL=${1:?Hugging Face model id}; NAME=${2:?output name under models/}
W=$(cd "$(dirname "$0")/.." && pwd)
IMG=nvcr.io/nvidia/tensorrt-llm/release:1.3.0
# Model Optimizer examples, pinned to the release matching the container's modelopt 0.46
[ -d "$W/third_party/Model-Optimizer" ] || \
  git clone --depth 1 --branch 0.46.1 https://github.com/NVIDIA/Model-Optimizer.git "$W/third_party/Model-Optimizer"
docker run --rm --gpus all --ipc=host -e TRTLLM_NO_USAGE_STATS=1 \
  -v "$W":/workspace/work -v "$HOME/.cache/huggingface":/root/.cache/huggingface $IMG bash -c "
  cd /workspace/work/third_party/Model-Optimizer/examples/hf_ptq &&
  python hf_ptq.py --pyt_ckpt_path $HF_MODEL --qformat fp8 --kv_cache_qformat fp8 \
    --calib_size 256 --export_path /workspace/work/models/$NAME
  rc=\$?; chown -R $(id -u):$(id -g) /workspace/work/models; exit \$rc"

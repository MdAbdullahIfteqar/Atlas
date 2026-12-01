#!/usr/bin/env bash
# Serve a model with vLLM's OpenAI-compatible server on port 8000 (needs an NVIDIA GPU, Linux/WSL).
#
#   scripts/serve_vllm.sh <hf-model-id>
#   scripts/serve_vllm.sh meta-llama/Llama-3.1-8B-Instruct
#
# Install vLLM separately (it's large and Linux-only): `uv pip install vllm`.
# Gated models need HF_TOKEN set.

set -euo pipefail   # stop on errors, unset variables and failed pipes

if [ $# -ne 1 ]; then
  echo "usage: $0 <hf-model-id>" >&2
  exit 2
fi
MODEL="$1"

# --max-model-len 4096: longest prompt + answer in tokens; smaller = less GPU memory for the
#   KV cache (the per-request attention memory). Enough for RAG prompts with a few chunks.
# --gpu-memory-utilization 0.9: let vLLM use 90% of GPU memory (weights + KV cache).
exec vllm serve "$MODEL" --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.9

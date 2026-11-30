#!/usr/bin/env bash
# Serve the base model plus both adapters from ONE vLLM server (GPU, Linux/WSL).
#
#   scripts/serve_vllm_lora.sh <hf-base-model-id>
#   scripts/serve_vllm_lora.sh meta-llama/Llama-3.2-3B-Instruct
#
# A request picks an adapter by its "model" name: "atlas-lora", "atlas-qlora", or the base id.
# Note: the QLoRA adapter is served here on the bf16 base (its weights are compatible), while
# V5 in Commit 53 was measured on a 4-bit base. So serving results are logged as separate
# variants, V4-vllm and V5-vllm (configs/variants/v4_vllm.yaml, v5_vllm.yaml).

set -euo pipefail   # stop on errors, unset variables and failed pipes

if [ $# -ne 1 ]; then
  echo "usage: $0 <hf-base-model-id>" >&2
  exit 2
fi
BASE="$1"

# Local folders of the champion adapters (downloaded from the MLflow registry if needed).
LORA_DIR="$(uv run atlas finetune resolve models:/atlas-lora@champion)"
QLORA_DIR="$(uv run atlas finetune resolve models:/atlas-qlora@champion)"

# --enable-lora: accept adapters; --max-loras 2: both can be active in one batch;
# --max-lora-rank 64: the largest rank in the sweep (r=64).
exec vllm serve "$BASE" --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.9 \
  --enable-lora --max-loras 2 --max-lora-rank 64 \
  --lora-modules "atlas-lora=$LORA_DIR" "atlas-qlora=$QLORA_DIR"

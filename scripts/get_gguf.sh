#!/usr/bin/env bash
# Download the Q4_K_M and Q8_0 GGUF files of a model from Hugging Face into models/.
#
#   scripts/get_gguf.sh <hf-repo-id>
#   scripts/get_gguf.sh bartowski/Llama-3.2-3B-Instruct-GGUF
#
# Q4_K_M: 4-bit, smallest and fastest, small quality loss.
# Q8_0:   8-bit, about twice the size, close to the original quality.
# On Windows run it from Git Bash. Gated repos need HF_TOKEN set (see .env.example).

# -e: stop on the first failing command; -u: unset variables are errors;
# -o pipefail: a pipeline fails if any command in it fails.
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "usage: $0 <hf-repo-id>   e.g. $0 bartowski/Llama-3.2-3B-Instruct-GGUF" >&2
  exit 2
fi
REPO="$1"

# Run from the repo root no matter where the script was called from.
cd "$(dirname "$0")/.."
mkdir -p models

# `hf` is the Hugging Face Hub CLI. uvx runs it in a throwaway environment, so it doesn't
# have to be a project dependency. --include picks only the two quantizations we want
# (file names in GGUF repos end in e.g. "-Q4_K_M.gguf").
uvx --from huggingface_hub hf download "$REPO" \
  --include "*Q4_K_M.gguf" "*Q8_0.gguf" \
  --local-dir models

echo "Downloaded into models/:"
ls -lh models/*.gguf

#!/usr/bin/env bash
# Bad-change demo (Stage 13): a bad prompt is blocked in CI; a bad adapter is rolled back.
#   bash scripts/demo_bad_change.sh prompt     # part 1: needs the model server; local, no cluster
#   bash scripts/demo_bad_change.sh adapter    # part 2: needs a staging cluster (gateway, Prometheus)
set -euo pipefail
PART="${1:-prompt}"

if [[ "${PART}" == "prompt" ]]; then
  # 1. A deliberately bad prompt: v003_rag without the "cite chunk ids" rule, as a new draft.
  git switch -c demo/bad-prompt
  path=$(uv run atlas prompts bump v003_rag --part minor | awk '{print $2}')
  # Remove the citation rule (it spans two lines of the folded YAML string).
  python - "${path}" <<'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1])
rule = r"After each claim, cite the supporting chunk id in square\s+brackets, for example \[pmid-123::0\]\. "
p.write_text(re.sub(rule, "", p.read_text(encoding="utf-8")), encoding="utf-8")
PY
  sed -i 's/^prompt_id: .*/prompt_id: v003_rag@1.1.0/' configs/default.yaml
  uv run atlas prompts diff v003_rag@1.0.0 v003_rag@1.1.0
  # 2. The CI eval gate on this branch: accuracy/faithfulness drop -> exit 1 (blocked).
  if uv run atlas eval gate; then
    echo "UNEXPECTED: the gate passed the bad prompt"; exit 1
  fi
  echo "OK: the eval gate blocked the bad prompt (see eval/reports/ci_gate.md)"
  git checkout -- configs/default.yaml && git switch - && git branch -D demo/bad-prompt
  rm -f "${path}"
  exit 0
fi

# Part 2: a deliberately undertrained adapter (a few steps) as the canary on staging.
uv run atlas finetune lora --config configs/finetune/lora_base.yaml --set max_steps=10 \
  --set output_dir=outputs/lora/bad
# Serve it in vLLM next to the stable adapter as "atlas-lora-bad" (scripts/serve_vllm_lora.sh).
cat > /tmp/canary-bad.yaml <<EOF
$(sed 's/^canary: .*/canary: atlas-lora-bad/; s/^step_duration_min: .*/step_duration_min: 5/' configs/release/canary.yaml)
EOF
# The gateway splits traffic for "atlas" between atlas-lora (stable) and atlas-lora-bad; the
# controller sees the canary's verifier failures / errors jump and rolls back on its own.
if uv run atlas release canary start --config /tmp/canary-bad.yaml --rollout demo-bad; then
  echo "UNEXPECTED: the bad adapter was promoted"; exit 1
fi
uv run atlas release canary status --rollout demo-bad
echo "OK: rolled back automatically (alert posted in #atlas-approvals)"

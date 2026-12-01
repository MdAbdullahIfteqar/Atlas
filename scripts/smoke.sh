#!/usr/bin/env bash
# Stack smoke test: wait for the API to be ready, ask one question, check the JSON has a decision.
#   scripts/smoke.sh [base_url] [timeout_s]        (defaults: http://localhost:8000, 600)
set -euo pipefail
BASE="${1:-http://localhost:8000}"
TIMEOUT="${2:-600}"

echo "waiting for ${BASE}/readyz (up to ${TIMEOUT}s)..."
deadline=$((SECONDS + TIMEOUT))
until curl -fsS "${BASE}/readyz" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then
    echo "FAIL: not ready after ${TIMEOUT}s"; curl -sS "${BASE}/readyz" || true; exit 1
  fi
  sleep 5
done
echo "ready"

body=$(curl -fsS "${BASE}/v1/ask" -H "content-type: application/json" \
  -d '{"question": "Does metformin reduce cancer risk?"}')
echo "${body}"
# python is on every dev machine; jq may not be.
decision=$(printf '%s' "${body}" | python -c "import json, sys; print(json.load(sys.stdin).get('decision') or '')")
if [[ -z "${decision}" ]]; then
  echo "FAIL: no decision in the answer"; exit 1
fi
echo "OK: decision=${decision}"

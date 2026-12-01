#!/usr/bin/env bash
# Wait until the Docker stack can answer, then print where everything is (used by `make docker`).
#   scripts/stack_wait.sh [base_url] [timeout_s]      (defaults: http://localhost:8000, 1800)
#   scripts/stack_wait.sh deps                        (make docker-deps: no API container)
# First start is slow: the embed/rerank models download, Milvus is loaded from the FAISS index
# (milvus-load) and Ollama pulls the model (ollama-pull). Later starts take about a minute.
set -euo pipefail
BASE="${1:-http://localhost:8000}"
TIMEOUT="${2:-1800}"
STACK=(docker compose -f deploy/compose.full.yml --profile cpu --profile milvus)
deadline=$((SECONDS + TIMEOUT))

# A one-shot job's state: "running", "exited", or "" when the stack has no such service.
job_state() { "${STACK[@]}" ps -a --format '{{.Service}} {{.State}} {{.ExitCode}}' 2>/dev/null \
  | awk -v s="$1" '$1 == s {print $2, $3}'; }

wait_job() {  # $1 = service: wait until it exits; fail when it exits non-zero
  local state last=""
  echo "waiting for $1..."
  while :; do
    state=$(job_state "$1")
    case "${state}" in
      "exited 0"|"") return 0 ;;
      exited*)  # right after `up` ps can still show the previous run's exit: confirm it
        if [[ "${state}" == "${last:-}" ]]; then
          echo "FAIL: $1 exited with code ${state#exited }"; "${STACK[@]}" logs --tail 20 "$1"; exit 1
        fi ;;
    esac
    last="${state}"
    if (( SECONDS >= deadline )); then echo "FAIL: $1 still running after ${TIMEOUT}s"; exit 1; fi
    sleep 5
  done
}

wait_job milvus-load
wait_job ollama-pull

if [[ "${BASE}" == "deps" ]]; then  # `make docker-deps`: no API container; wait for embed/rerank
  for svc in http://127.0.0.1:8001 http://127.0.0.1:8002; do
    echo "waiting for ${svc}/readyz..."
    until curl -fsS "${svc}/readyz" >/dev/null 2>&1; do
      if (( SECONDS >= deadline )); then echo "FAIL: ${svc} not ready after ${TIMEOUT}s"; exit 1; fi
      sleep 5
    done
  done
  cat <<'EOF'

Backing services are up (everything except the API). Run the API on the host with:
  VS Code: Run and Debug > "Atlas: API server (Docker services)", or in PowerShell:
  $env:ATLAS_CONFIG="configs/default.yaml"; $env:OLLAMA_URL="http://127.0.0.1:11435"
  $env:MILVUS_URI="http://127.0.0.1:19531"; $env:EMBED_URL="http://127.0.0.1:8001"
  $env:RERANK_URL="http://127.0.0.1:8002"; $env:REDIS_URL="redis://127.0.0.1:6379/0"
  $env:MLFLOW_TRACKING_URI="http://127.0.0.1:5001"; uv run atlas serve api --port 8000
Stop: make stack-down
EOF
  exit 0
fi

echo "waiting for ${BASE}/readyz..."
until curl -fsS "${BASE}/readyz" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then
    echo "FAIL: API not ready after ${TIMEOUT}s"; curl -sS "${BASE}/readyz" || true
    "${STACK[@]}" ps; exit 1
  fi
  sleep 5
done

cat <<EOF

Atlas is up.
  Chat page        ${BASE}/
  API docs         ${BASE}/docs
  Health           ${BASE}/readyz
  Containers       make docker-ps
  Logs             make docker-logs
  Stop             make stack-down      (data volumes are kept)
EOF

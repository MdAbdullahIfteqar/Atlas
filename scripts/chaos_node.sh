#!/usr/bin/env bash
# Node-failure drill: during a 50-user load test, cordon and drain one worker node, wait 3
# minutes, uncordon it, and record the error rate during the drain in results/load/drain.json.
#   bash scripts/chaos_node.sh [host] [node]   (node defaults to the first kind worker)
set -euo pipefail
HOST="${1:-http://atlas.localtest.me}"
NODE="${2:-$(kubectl get nodes -l '!node-role.kubernetes.io/control-plane' -o jsonpath='{.items[0].metadata.name}')}"
OUT=results/load
mkdir -p "${OUT}"

uv run --extra load locust -f loadtest/locustfile.py --host "${HOST}" --headless -u 50 -r 10 \
  -t 8m --csv "${OUT}/drain" --csv-full-history --only-summary &
LOCUST=$!
sleep 90                                              # let the load settle first

start=$(date +%s)
echo "draining ${NODE}"
kubectl cordon "${NODE}"
kubectl drain "${NODE}" --ignore-daemonsets --delete-emptydir-data --timeout=180s || true
sleep 180
kubectl uncordon "${NODE}"
end=$(date +%s)
echo "uncordoned ${NODE}"
wait "${LOCUST}" || true

uv run python - "${OUT}/drain_stats_history.csv" "${start}" "${end}" > "${OUT}/drain.json" <<'EOF'
import json, sys
from pathlib import Path
from atlas.perf.load_report import drain_error_rate
result = drain_error_rate(Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
print(json.dumps({**result, "threshold": 0.02, "node": "drained"}))
EOF
cat "${OUT}/drain.json"

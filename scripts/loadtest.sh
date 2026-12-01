#!/usr/bin/env bash
# Run the Locust load test at 10, 50 and 100 users for 5 minutes each; CSVs in results/load/.
#   bash scripts/loadtest.sh [host] [duration]      (defaults: http://atlas.localtest.me, 5m)
# Also snapshots the API's cache counters per level (cache_u<users>.json) from /metrics.
set -euo pipefail
HOST="${1:-http://atlas.localtest.me}"
DURATION="${2:-5m}"
OUT=results/load
mkdir -p "${OUT}"

cache_snapshot() {  # hit/miss totals of atlas_cache_lookups_total
  curl -fsS "${HOST}/metrics" 2>/dev/null | python -c '
import json, re, sys
text = sys.stdin.read()
get = lambda r: sum(float(v) for v in re.findall(r"atlas_cache_lookups_total\{result=\"" + r + r"\"\} ([0-9.e+]+)", text))
print(json.dumps({"hit": get("hit"), "miss": get("miss")}))' || echo '{"hit": 0, "miss": 0}'
}

for users in 10 50 100; do
  before=$(cache_snapshot)
  uv run --extra load locust -f loadtest/locustfile.py --host "${HOST}" --headless \
    -u "${users}" -r "$(( users / 5 > 0 ? users / 5 : 1 ))" -t "${DURATION}" \
    --csv "${OUT}/u${users}" --only-summary
  after=$(cache_snapshot)
  python - "${before}" "${after}" > "${OUT}/cache_u${users}.json" <<'EOF'
import json, sys
b, a = json.loads(sys.argv[1]), json.loads(sys.argv[2])
print(json.dumps({"hit": a["hit"] - b["hit"], "miss": a["miss"] - b["miss"]}))
EOF
done
echo "done: uv run atlas report load --dir ${OUT}"

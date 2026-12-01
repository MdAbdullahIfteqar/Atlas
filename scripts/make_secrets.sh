#!/usr/bin/env bash
# Create (or update) the Kubernetes Secret "atlas-secrets" from .env. Nothing is written to
# disk or committed: the YAML goes straight from kubectl to the cluster.
#   bash scripts/make_secrets.sh [env_file] [secret_name]
set -euo pipefail
ENV_FILE="${1:-.env}"
NAME="${2:-atlas-secrets}"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "no ${ENV_FILE}: creating an empty ${NAME} (Slack/email tools will be unavailable)"
  kubectl create secret generic "${NAME}" --dry-run=client -o yaml | kubectl apply -f -
  exit 0
fi
kubectl create secret generic "${NAME}" --from-env-file="${ENV_FILE}" --dry-run=client -o yaml \
  | kubectl apply -f -
echo "secret ${NAME} updated from ${ENV_FILE} ($(grep -c '=' "${ENV_FILE}") keys)"

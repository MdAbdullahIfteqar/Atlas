#!/usr/bin/env bash
# Create the local kind cluster for Atlas: 3 nodes, the Atlas images, ingress-nginx, configs
# and secrets.   bash scripts/kind_up.sh      (needs docker, kind, kubectl; images built first)
set -euo pipefail
CLUSTER="${CLUSTER:-atlas}"
INGRESS_NGINX_VERSION="${INGRESS_NGINX_VERSION:-controller-v1.12.1}"
IMAGES=(atlas-api:latest atlas-embed:latest atlas-rerank:latest atlas-mcp:latest)

if ! kind get clusters | grep -qx "${CLUSTER}"; then
  kind create cluster --name "${CLUSTER}" --config deploy/kind/cluster.yaml
fi

# kind nodes can't see the host's Docker images: copy them in (no registry needed).
for image in "${IMAGES[@]}"; do
  kind load docker-image "${image}" --name "${CLUSTER}"
done

# ingress-nginx, the kind flavour (pinned version), then wait for the controller.
kubectl apply -f "https://raw.githubusercontent.com/kubernetes/ingress-nginx/${INGRESS_NGINX_VERSION}/deploy/static/provider/kind/deploy.yaml"
kubectl wait --namespace ingress-nginx --for=condition=ready pod \
  --selector=app.kubernetes.io/component=controller --timeout=300s

# The top-level configs/*.yaml as a ConfigMap mounted at /app/configs (not baked in images).
kubectl create configmap atlas-configs --from-file=configs/ --dry-run=client -o yaml \
  | kubectl apply -f -

bash scripts/make_secrets.sh
echo "cluster ${CLUSTER} ready: make helm-install"

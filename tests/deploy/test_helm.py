"""Tests for the Helm chart (Commit 79).

helm lint / helm template tests need the helm binary (skipped without it). The integration test
needs a kind cluster: make kind-up && make helm-install, then
`uv run pytest tests/deploy/test_helm.py -m integration`.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "atlas"
HELM = shutil.which("helm")
needs_helm = pytest.mark.skipif(HELM is None, reason="helm binary not installed")


def _render(*extra: str) -> list[dict[str, Any]]:
    out = subprocess.run([HELM, "template", "atlas", str(CHART), "-f",
                          str(CHART / "values.yaml"), *extra],
                         capture_output=True, text=True, check=True)  # fmt: skip
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def test_values_and_chart_structure() -> None:
    """Without helm: values parse, the API has 2 replicas, a PDB and node spread; Slack's
    token is the only secret, by name only."""
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))
    yaml.safe_load((CHART / "values-prod.yaml").read_text(encoding="utf-8"))
    api = values["services"]["api"]
    assert api["replicas"] == 2 and api["pdbMinAvailable"] == 1 and api["spreadAcrossNodes"]
    secret_users = {n: s["secretEnv"] for n, s in values["services"].items() if s.get("secretEnv")}
    assert secret_users == {"mcp-slack": ["SLACK_BOT_TOKEN"]}
    text = "\n".join(p.read_text(encoding="utf-8") for p in CHART.rglob("*.yaml"))
    assert not re.search(r"xox[abpr]-", text)
    for name in ("deployments.yaml", "ingress.yaml", "redis.yaml", "tests/test-api.yaml"):
        assert (CHART / "templates" / name).exists()


@needs_helm
def test_helm_lint() -> None:
    """helm lint passes."""
    subprocess.run([HELM, "lint", str(CHART), "-f", str(CHART / "values.yaml")], check=True)


@needs_helm
def test_helm_template_renders() -> None:
    """api: 2 replicas, readiness on /readyz; a PDB with minAvailable 1; no secret values."""
    docs = _render()
    by = {(d["kind"], d["metadata"]["name"]): d for d in docs}
    api = by[("Deployment", "atlas-api")]
    assert api["spec"]["replicas"] == 2
    container = api["spec"]["template"]["spec"]["containers"][0]
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert by[("PodDisruptionBudget", "atlas-api")]["spec"]["minAvailable"] == 1
    rendered = json.dumps(docs)
    assert not re.search(r"SLACK_BOT_TOKEN=\S", rendered)


@pytest.mark.integration
@pytest.mark.slow
def test_helm_test_on_kind() -> None:
    """helm test passes and the api pods run on 2 different nodes."""
    subprocess.run(["helm", "test", "atlas", "--timeout", "10m"], check=True)
    out = subprocess.run(["kubectl", "get", "pods", "-l", "app.kubernetes.io/component=api",
                          "-o", "jsonpath={.items[*].spec.nodeName}"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    assert len(set(out.stdout.split())) == 2

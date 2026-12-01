"""Tests for the full-stack Compose file and Dockerfiles (Commit 78).

Unit tests only read files. The integration test builds and starts the stack:
`uv run pytest tests/deploy/test_full_compose.py -m integration` (slow: images, models).
"""

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "deploy" / "compose.full.yml"
DOCKERFILES = sorted((ROOT / "docker").glob("Dockerfile.*"))
# Token-shaped literals (Slack, OpenAI-style, GitHub, AWS, long hex/base64 blobs).
TOKEN = re.compile(r"xox[abpr]-|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{12,}"
                   r"|^[A-Za-z0-9+/=_-]{40,}$")  # fmt: skip
SECRET_KEY = re.compile(r"TOKEN|SECRET|PASSWORD|API_KEY", re.IGNORECASE)


def _services() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


def _env(service: dict[str, Any]) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env)
    return {k: str(v) for k, v in env.items()}


def test_compose_health_dependencies_and_secrets() -> None:
    """Healthchecks everywhere, api waits for healthy embed/rerank/redis, no secret literals."""
    services = _services()
    one_shot = {"ollama-pull", "milvus-load"}  # jobs that run once and exit
    long_running = {n: s for n, s in services.items() if n not in one_shot}
    assert all("healthcheck" in s for s in long_running.values()), "every service needs one"
    deps = services["api"]["depends_on"]
    # The API starts only after Milvus is filled from the FAISS index (first start).
    assert deps["milvus-load"]["condition"] == "service_completed_successfully"
    for name in ("embed", "rerank", "redis"):
        assert deps[name]["condition"] == "service_healthy"
    for name, service in services.items():
        for key, value in _env(service).items():
            assert not TOKEN.search(value), f"{name}.{key} looks like a token"
            if SECRET_KEY.search(key):  # secrets only by reference: ${VAR} from .env
                assert value.startswith("${"), f"{name}.{key} must come from .env"


def test_deps_override_is_local_only() -> None:
    """compose.deps.yml publishes backing services on 127.0.0.1 only, and never the api."""
    deps = yaml.safe_load((ROOT / "deploy" / "compose.deps.yml").read_text(encoding="utf-8"))
    services = deps["services"]
    assert "api" not in services  # the API runs on the host (VS Code debugger)
    assert set(services) <= set(_services())  # only overrides services that exist
    for name, service in services.items():
        for port in service["ports"]:
            assert port.startswith("127.0.0.1:"), f"{name} must not listen on all interfaces"


@pytest.mark.parametrize("path", DOCKERFILES, ids=lambda p: p.name)
def test_dockerfiles_non_root_and_no_env(path: Path) -> None:
    """Each image ends as a non-root USER and never copies .env."""
    text = path.read_text(encoding="utf-8")
    users = re.findall(r"^USER\s+(\S+)", text, re.MULTILINE)
    assert users and users[-1] not in ("root", "0")
    assert not re.search(r"^(COPY|ADD)\s.*\.env\b", text, re.MULTILINE)
    assert ".env" in (ROOT / ".dockerignore").read_text(encoding="utf-8")


@pytest.mark.integration
@pytest.mark.slow
def test_stack_smoke() -> None:
    """make stack-up (cpu + milvus) then make stack-smoke exits 0."""
    subprocess.run(["make", "stack-up"], cwd=ROOT, check=True, timeout=3600)
    result = subprocess.run(["make", "stack-smoke"], cwd=ROOT, timeout=900)
    assert result.returncode == 0

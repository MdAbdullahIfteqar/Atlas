"""Tests for the MLflow tracking stack (Commit 02).

Unit tests read deploy/docker-compose.yml, the Makefile and .env.example (no Docker needed).
Integration tests need the stack running: `make up`, then `uv run pytest -m integration`.
"""

import json
import os
import re
import urllib.request  # standard-library HTTP client: no extra dependency for two requests
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy" / "docker-compose.yml"
# Use MLFLOW_TRACKING_URI if set (e.g. MLflow on another machine), else the local default.
# rstrip("/") so f"{MLFLOW_URL}/health" never ends up with "//".
MLFLOW_URL = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000").rstrip("/")


@pytest.fixture(scope="module")  # parsed once, shared by every test in this file
def services() -> dict[str, Any]:
    """Parsed `services` block of the compose file."""
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


def _command(service: dict[str, Any]) -> str:
    """A service's command as one string, whether the YAML stored a list or a string."""
    cmd = service["command"]
    return " ".join(cmd) if isinstance(cmd, list) else cmd


# --- unit: compose file -------------------------------------------------------------------------


def test_both_services_defined(services: dict[str, Any]) -> None:
    """Both services exist (<= on two sets means "is a subset of")."""
    assert {"postgres", "mlflow"} <= services.keys()


def test_postgres_service(services: dict[str, Any]) -> None:
    """Image, credentials, data volume and healthcheck match the spec."""
    pg = services["postgres"]
    assert pg["image"] == "postgres:16"
    assert pg["environment"] == {
        "POSTGRES_USER": "mlflow",
        "POSTGRES_PASSWORD": "mlflow",
        "POSTGRES_DB": "mlflow",
    }
    # Volume entries look like "pgdata:/var/lib/postgresql/data".
    assert any(v.startswith("pgdata:") for v in pg["volumes"])
    assert "pg_isready" in " ".join(pg["healthcheck"]["test"])


def test_pgdata_is_named_volume() -> None:
    """pgdata is declared at the top level, so Docker manages it as a named volume."""
    compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert "pgdata" in compose["volumes"]


def test_mlflow_image_is_pinned(services: dict[str, Any]) -> None:
    """The MLflow image uses an exact version tag, never "latest"."""
    image = services["mlflow"]["image"]
    assert image.startswith("ghcr.io/mlflow/mlflow:")
    tag = image.split(":", 1)[1]                  # "ghcr.io/mlflow/mlflow:v3.18.0" -> "v3.18.0"
    # fullmatch: the whole tag must look like 3.18.0 or v3.18.0
    assert tag != "latest" and re.fullmatch(r"v?\d+\.\d+\.\d+", tag), f"unpinned tag: {tag}"


def test_mlflow_command(services: dict[str, Any]) -> None:
    """The startup command installs the DB driver and runs mlflow server with the right flags."""
    cmd = _command(services["mlflow"])
    assert "pip install" in cmd and "psycopg2-binary" in cmd
    assert "mlflow server" in cmd
    assert "--host 0.0.0.0" in cmd and "--port 5000" in cmd
    # +psycopg2 is optional: it pins the driver SQLAlchemy uses (see the compose file comment)
    uri = r"postgresql(\+psycopg2)?://mlflow:mlflow@postgres:5432/mlflow"
    assert re.search(rf"--backend-store-uri {uri}\b", cmd)
    assert "--artifacts-destination /mlartifacts" in cmd


def test_mlflow_wiring(services: dict[str, Any]) -> None:
    """Artifact volume, start order and published port."""
    mlflow = services["mlflow"]
    assert "./mlartifacts:/mlartifacts" in mlflow["volumes"]
    assert mlflow["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert "5000:5000" in mlflow["ports"]


# --- unit: Makefile and .env.example -----------------------------------------------------------


def test_makefile_targets() -> None:
    """make up / down / logs exist and drive this compose file."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("up", "down", "logs"):
        # re.M lets ^ match at the start of every line, where a target name like "up:" sits.
        assert re.search(rf"^{target}:", makefile, re.M), f"missing make target: {target}"
    assert "docker compose -f deploy/docker-compose.yml" in makefile
    assert "up -d" in makefile


def test_env_example_tracking_uri() -> None:
    """.env.example points the MLflow client at the local server by default."""
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "MLFLOW_TRACKING_URI=http://localhost:5000" in lines


# --- integration: running stack ----------------------------------------------------------------
# Skipped by default (see addopts in pyproject.toml). Run with: uv run pytest -m integration


@pytest.mark.integration
def test_mlflow_health() -> None:
    """MLflow's /health endpoint answers 200 "OK"."""
    with urllib.request.urlopen(f"{MLFLOW_URL}/health", timeout=5) as resp:
        assert resp.status == 200
        assert resp.read().decode().strip() == "OK"


@pytest.mark.integration
def test_mlflow_backend_store_reachable() -> None:
    """Listing experiments goes through Postgres; the Default experiment always exists."""
    # MLflow REST API: POST a JSON body to search experiments.
    req = urllib.request.Request(
        f"{MLFLOW_URL}/api/2.0/mlflow/experiments/search",
        data=json.dumps({"max_results": 10}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        names = [e["name"] for e in json.load(resp)["experiments"]]
    assert "Default" in names

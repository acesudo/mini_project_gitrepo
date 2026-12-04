"""
Module 12 — Deployment Configuration Validation Tests.

Verifies:
1. Dockerfile exists, uses Python slim base, non-root user, exposes 8000, and defines HEALTHCHECK.
2. .dockerignore excludes sensitive/local files (.env, .venv, .git, data, *.db).
3. docker-compose.yml parses cleanly with PyYAML and wires db (Postgres 16) + backend services,
   healthchecks, depends_on service_healthy, volumes, and environment variables.
4. module12/entrypoint.sh and module12/README.md exist and reference valid app factory targets.
5. requirements.txt includes psycopg2-binary and .env.example defines Compose database keys.
"""

from pathlib import Path
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_dockerfile_directives():
    dockerfile = ROOT_DIR / "Dockerfile"
    assert dockerfile.is_file()
    text = dockerfile.read_text(encoding="utf-8")

    assert "FROM python:" in text
    assert "EXPOSE 8000" in text
    assert "USER appuser" in text
    assert "HEALTHCHECK" in text
    assert "/health" in text
    assert "--no-deps" in text  # preserves numpy>=2.0.0 compatibility
    assert "<5.0.0" in text  # pins OpenCV 4.x for CascadeClassifier compatibility
    assert 'ENTRYPOINT ["/app/module12/entrypoint.sh"]' in text


def test_dockerignore_excludes_secrets_and_caches():
    dockerignore = ROOT_DIR / ".dockerignore"
    assert dockerignore.is_file()
    lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines()}

    for required in [".git/", ".venv/", ".env", "*.db", "data/", "__pycache__/"]:
        assert required in lines, f"Missing '{required}' in .dockerignore"


def test_docker_compose_topology():
    compose_file = ROOT_DIR / "docker-compose.yml"
    assert compose_file.is_file()
    data = yaml.safe_load(compose_file.read_text(encoding="utf-8"))

    assert "services" in data
    services = data["services"]
    assert "db" in services
    assert "backend" in services

    # Database service checks
    db = services["db"]
    assert "postgres:16" in db["image"]
    assert "healthcheck" in db
    assert "pg_isready" in " ".join(db["healthcheck"]["test"])
    assert any("postgres_data" in vol for vol in db["volumes"])

    # Backend service checks
    backend = services["backend"]
    assert backend["depends_on"]["db"]["condition"] == "service_healthy"
    assert any("8000" in str(port) for port in backend["ports"])
    assert "DATABASE_URL" in backend["environment"]
    assert "postgresql+psycopg2://" in backend["environment"]["DATABASE_URL"]
    assert "SECRET_KEY" in backend["environment"]
    assert "BIOMETRIC_HMAC_KEY" in backend["environment"]
    assert "healthcheck" in backend

    # Named volumes declared
    assert "volumes" in data
    assert "postgres_data" in data["volumes"]
    assert "torch_cache" in data["volumes"]


def test_entrypoint_and_deployment_docs():
    entrypoint = ROOT_DIR / "module12" / "entrypoint.sh"
    readme = ROOT_DIR / "module12" / "README.md"
    assert entrypoint.is_file()
    assert readme.is_file()

    ep_text = entrypoint.read_text(encoding="utf-8")
    assert "uvicorn module7.app:create_app --factory" in ep_text
    assert "AttendanceManager()" in ep_text

    req_text = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "psycopg2-binary" in req_text

    env_text = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    for key in ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "SECRET_KEY", "AUTH_ENABLED"]:
        assert key in env_text


def test_cloud_deployment_configs_render_and_railway(monkeypatch):
    from module6.database import get_database_url

    # 1. Dynamic PORT support in entrypoint
    ep_text = (ROOT_DIR / "module12" / "entrypoint.sh").read_text(encoding="utf-8")
    assert "${PORT:-8000}" in ep_text

    # 2. Render Blueprint validation
    render_file = ROOT_DIR / "render.yaml"
    assert render_file.is_file()
    render_data = yaml.safe_load(render_file.read_text(encoding="utf-8"))
    assert render_data["services"][0]["runtime"] == "docker"
    assert render_data["services"][0]["healthCheckPath"] == "/health"
    assert render_data["databases"][0]["name"] == "face-attendance-db"

    # 3. Railway TOML validation
    railway_file = ROOT_DIR / "railway.toml"
    assert railway_file.is_file()
    railway_text = railway_file.read_text(encoding="utf-8")
    assert 'builder = "DOCKERFILE"' in railway_text
    assert 'healthcheckPath = "/health"' in railway_text

    # 4. Cloud deployment guide exists
    assert (ROOT_DIR / "module12" / "CLOUD_DEPLOY.md").is_file()

    # 5. Database URL normalization for Render/Railway Postgres URIs
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@host:5432/db")
    assert get_database_url() == "postgresql+psycopg2://user:pass@host:5432/db"

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@host:5432/db")
    assert get_database_url() == "postgresql+psycopg2://user:pass@host:5432/db"

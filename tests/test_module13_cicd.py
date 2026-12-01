"""
Module 13 — CI/CD Configuration Validation Tests.

Verifies:
1. .github/workflows/ci.yml parses cleanly via PyYAML.
2. Pipeline triggers on push and pull_request targeting main.
3. Defines both 'test' (Python matrix running pytest tests/ -v) and
   'docker-check' (dependent on 'test', validating Compose & Docker build).
4. .github/pull_request_template.md and module13/README.md exist with required content.
"""

from pathlib import Path
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_github_actions_workflow_structure():
    ci_path = ROOT_DIR / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), f"Missing CI workflow at {ci_path}"

    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    # Support either "on" string or True boolean key if edited externally
    triggers = data.get("on") or data.get(True)
    assert triggers is not None
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]

    jobs = data["jobs"]
    assert "test" in jobs
    assert "docker-check" in jobs

    # Test job assertions
    test_job = jobs["test"]
    py_versions = test_job["strategy"]["matrix"]["python-version"]
    assert "3.11" in py_versions
    assert "3.12" in py_versions

    test_steps_text = "\n".join(str(step.get("run", "")) for step in test_job["steps"])
    assert "pytest tests/ -v" in test_steps_text
    assert "--no-deps" in test_steps_text

    # Docker check job assertions
    docker_job = jobs["docker-check"]
    assert docker_job.get("needs") == "test"
    docker_steps_text = "\n".join(str(step.get("run", "")) for step in docker_job["steps"])
    assert "docker compose config" in docker_steps_text
    assert "docker build" in docker_steps_text


def test_pr_template_and_cicd_docs_present():
    pr_tpl = ROOT_DIR / ".github" / "pull_request_template.md"
    readme = ROOT_DIR / "module13" / "README.md"

    assert pr_tpl.is_file()
    assert readme.is_file()

    pr_text = pr_tpl.read_text(encoding="utf-8")
    assert "pytest tests/ -v" in pr_text
    assert "Verification Checklist" in pr_text

    readme_text = readme.read_text(encoding="utf-8")
    assert "Protected" in readme_text
    assert "main" in readme_text
    assert "docker-check" in readme_text

import tomllib
from pathlib import Path

import pytest

from kirana.config import Settings
from kirana.logging_setup import redact

ROOT = Path(__file__).resolve().parents[1]


def test_ignore_rules() -> None:
    rules = set((ROOT / ".gitignore").read_text().splitlines())
    assert {".env", ".venv-local/", ".uv-cache/"} <= rules
    assert ".venv-local/" in (ROOT / ".dockerignore").read_text().splitlines()


def test_ci_checks() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "ruff format --check" in workflow
    assert "uv sync --frozen" in workflow
    assert "UV_PROJECT_ENVIRONMENT: .venv-local" in workflow
    assert "test -f frontend/package.json" in workflow


def test_env_example_matches_settings() -> None:
    variables = {
        line.split("=", 1)[0].lower()
        for line in (ROOT / ".env.example").read_text().splitlines()
        if line and not line.startswith("#")
    }
    assert variables == set(Settings.model_fields)


@pytest.mark.parametrize(
    "value", ["shop@example.com", "+91 98765 43210", "9876543210", "27ABCDE1234F1Z5"]
)
def test_redact(value: str) -> None:
    assert value not in redact(f"contact {value}")


@pytest.mark.parametrize(
    "value",
    [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.synthetic-signature",
        "Bearer synthetic-access-token",
        "eyJhbGciOiJIUzI1NiJ9",
        "gsk_synthetic_key_1234567890",
        "INV-1003.pdf",
        "supplier invoice.PDF",
    ],
)
def test_redact_tokens_keys_and_filenames(value: str) -> None:
    assert value not in redact(f"sensitive: {value}")


def test_python_pin() -> None:
    assert (ROOT / ".python-version").read_text().strip() == "3.11"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["requires-python"] == ">=3.11,<3.12"

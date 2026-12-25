import sys
from collections.abc import Mapping
from urllib.parse import urlsplit

from pydantic_settings import DotEnvSettingsSource, EnvSettingsSource
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from kirana.config import Settings

REQUIRED = (
    "GROQ_API_KEY",
    "DATABASE_URL",
    "KIRANA_API_KEY",
    "SESSION_SECRET",
    "CORS_ORIGINS",
    "LLM_MODEL",
    "ROUTER_MODEL",
)
OPTIONAL = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST")


def read_environment() -> dict[str, str]:
    sources = [EnvSettingsSource(Settings), DotEnvSettingsSource(Settings, env_file=".env")]
    values: dict[str, str] = {}
    for name in ("APP_ENV", *REQUIRED, *OPTIONAL):
        field = Settings.model_fields[name.lower()]
        for source in sources:
            value, _, _ = source.get_field_value(field, name.lower())
            if value is not None:
                values[name] = str(value)
                break
    return values


def check_environment(values: Mapping[str, str]) -> dict[str, bool]:
    checks = {name: bool(values.get(name, "").strip()) for name in REQUIRED}
    try:
        url = make_url(values.get("DATABASE_URL", ""))
        checks["DATABASE_URL"] = (
            url.drivername in {"postgresql", "postgresql+psycopg"}
            and bool(url.host)
            and url.query.get("sslmode") == "require"
        )
    except (ArgumentError, ValueError):
        checks["DATABASE_URL"] = False
    origins = [origin.strip() for origin in values.get("CORS_ORIGINS", "").split(",")]
    try:
        checks["CORS_ORIGINS"] = all(
            (url := urlsplit(origin)).scheme == "https"
            and bool(url.hostname)
            and not url.username
            and not url.password
            and not url.path
            and not url.query
            and not url.fragment
            and "*" not in origin
            for origin in origins
        )
    except ValueError:
        checks["CORS_ORIGINS"] = False
    return checks


def main() -> int:
    values = read_environment()
    production = values.get("APP_ENV", "development").strip() == "production"
    checks = check_environment(values) if production else {}
    for name, valid in checks.items():
        sys.stdout.write(f"{name}: {'OK' if valid else 'MISSING'}\n")
    for name in OPTIONAL:
        present = bool(values.get(name, "").strip())
        sys.stdout.write(f"{name} (optional): {'OK' if present else 'MISSING'}\n")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

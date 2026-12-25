import importlib.util
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from test_api import HEADERS, api_context

from kirana import tracing
from kirana.api import main as api_main
from kirana.config import Settings
from kirana.db import session as db_session
from kirana.graph import service as graph_service

ROOT = Path(__file__).resolve().parents[1]


def load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_env", ROOT / "scripts" / "check_env.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("driver", ["postgresql", "postgresql+psycopg"])
def test_postgres_engine_has_small_pool_and_preserves_query(driver: str) -> None:
    settings = Settings(
        _env_file=None,
        database_url=f"{driver}://demo:private@neon.test/db?sslmode=require&channel_binding=require",
    )
    engine = db_session.create_db_engine(settings)
    try:
        assert engine.url.drivername == "postgresql+psycopg"
        assert engine.url.query == {"sslmode": "require", "channel_binding": "require"}
        assert engine.pool.size() == 3 and engine.pool._max_overflow == 2
        assert engine.pool._pre_ping and engine.pool._recycle == 300
        assert graph_service._conninfo(settings) == (
            "postgresql://demo:private@neon.test/db?sslmode=require&channel_binding=require"
        )
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_startup_retries_transient_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = AsyncMock(
        side_effect=[
            OperationalError("connect", {}, RuntimeError("private")),
            psycopg.OperationalError("private"),
            None,
        ]
    )
    sleep = AsyncMock()
    monkeypatch.setattr(db_session.asyncio, "sleep", sleep)
    await db_session.retry_startup(operation)
    assert operation.await_count == 3 and sleep.await_count == 2


@pytest.mark.asyncio
async def test_startup_retry_deadline_is_bounded_and_safe() -> None:
    operation = AsyncMock(side_effect=psycopg.OperationalError("private connection string"))
    with pytest.raises(db_session.DatabaseStartupError) as error:
        await db_session.retry_startup(operation, deadline_seconds=0.01)
    assert "private" not in str(error.value)
    assert 1 <= operation.await_count <= 2


@pytest.mark.asyncio
async def test_startup_does_not_retry_programming_errors() -> None:
    operation = AsyncMock(side_effect=ValueError("Bad configuration"))
    with pytest.raises(ValueError):
        await db_session.retry_startup(operation)
    operation.assert_awaited_once()


@pytest.mark.asyncio
async def test_checkpointer_connection_retries_then_initializes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    saver.setup = AsyncMock()
    attempts = 0

    @asynccontextmanager
    async def connection(conninfo: str, **kwargs: object) -> object:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise psycopg.OperationalError("Neon is waking up")
        yield saver

    monkeypatch.setattr(graph_service.AsyncPostgresSaver, "from_conn_string", connection)
    monkeypatch.setattr(db_session.asyncio, "sleep", AsyncMock())
    engine = create_engine("sqlite+pysqlite:///:memory:")
    service = graph_service.KiranaService(
        Settings(_env_file=None),
        session_factory=sessionmaker(engine),
    )
    try:
        await service.initialize()
        graph = service._graph
        await service.initialize()
        assert service.is_ready and service._graph is graph and attempts == 2
        saver.setup.assert_awaited_once()
    finally:
        await service.aclose()
        engine.dispose()


def test_upload_directory_is_created_during_startup(tmp_path: Path) -> None:
    with api_context(tmp_path) as (_, _, settings):
        assert settings.upload_dir.is_dir()


def test_failed_startup_keeps_health_live_and_readiness_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        api_main,
        "retry_startup",
        AsyncMock(side_effect=db_session.DatabaseStartupError("Database startup timed out")),
    )
    with api_context(tmp_path) as (client, fake, _):
        assert client.get("/health").status_code == 200
        readiness = client.get("/ready")
        assert readiness.status_code == 503 and readiness.json() == {"status": "unavailable"}
        assert client.post("/threads").status_code == 401
        assert client.post("/threads", headers=HEADERS).status_code == 503
        assert fake.is_ready is False


def production_values() -> dict[str, str]:
    return {
        "APP_ENV": "production",
        "GROQ_API_KEY": "private-groq-value",
        "DATABASE_URL": "postgresql+psycopg://demo:private@neon.test/db?sslmode=require",
        "KIRANA_API_KEY": "private-api-value",
        "SESSION_SECRET": "private-session-value",
        "CORS_ORIGINS": "https://shop.example.test",
        "LLM_MODEL": "groq/test-main",
        "ROUTER_MODEL": "groq/test-router",
    }


@pytest.mark.parametrize(
    "variable",
    [
        "GROQ_API_KEY",
        "DATABASE_URL",
        "KIRANA_API_KEY",
        "SESSION_SECRET",
        "CORS_ORIGINS",
        "LLM_MODEL",
        "ROUTER_MODEL",
    ],
)
def test_env_check_reports_missing_variables_without_values(
    variable: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = load_checker()
    values = production_values()
    values[variable] = ""
    monkeypatch.setattr(checker, "read_environment", lambda: values)
    assert checker.main() == 1
    output = capsys.readouterr().out
    assert f"{variable}: MISSING" in output
    assert "private" not in output and "https://" not in output


@pytest.mark.parametrize(
    "variable,value",
    [
        ("DATABASE_URL", "postgresql://demo:private@neon.test/db?sslmode=prefer"),
        ("DATABASE_URL", "postgresql://demo:private@neon.test/db?other=sslmode%3Drequire"),
        ("CORS_ORIGINS", "https://shop.example.test,http://insecure.example.test"),
    ],
)
def test_env_check_rejects_missing_tls_or_insecure_origins(variable: str, value: str) -> None:
    values = production_values()
    values[variable] = value
    assert load_checker().check_environment(values)[variable] is False


def test_langfuse_is_optional_for_production(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = load_checker()
    monkeypatch.setattr(checker, "read_environment", production_values)
    assert checker.main() == 0
    assert "LANGFUSE_PUBLIC_KEY (optional): MISSING" in capsys.readouterr().out


def test_tracing_flushes_configured_client_on_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(tracing, "Langfuse", constructor)
    tracer = tracing.RequestTracer(
        Settings(
            _env_file=None,
            langfuse_public_key="unit-public",
            langfuse_secret_key="unit-secret",
        )
    )
    tracer.close()
    constructor.return_value.flush.assert_called_once()

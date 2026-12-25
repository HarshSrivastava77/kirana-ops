import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from kirana import tracing
from kirana.api import __main__ as entrypoint
from kirana.api import main as api_main
from kirana.config import Settings
from kirana.db.schema import Base, Thread
from kirana.graph.service import RunResult, ThreadNotInterrupted, ThreadState
from kirana.llm import LLMRateLimitError

HEADERS = {"X-API-Key": "unit-script-key"}


class FakeService:
    def __init__(self, factory: sessionmaker[Session]) -> None:
        self.factory = factory
        self.states: dict[str, ThreadState] = {}
        self.is_ready = False
        self.message_error: Exception | None = None
        self.delay = 0.0

    async def initialize(self) -> None:
        self.is_ready = True

    async def aclose(self) -> None:
        self.is_ready = False

    async def start_thread(self, owner_sid: str = "scripts") -> str:
        thread = uuid4().hex
        with self.factory() as session, session.begin():
            session.add(Thread(id=thread, owner_sid=owner_sid))
        self.states[thread] = ThreadState(thread_id=thread)
        return thread

    async def add_files(self, thread_id: str, paths: list[str]) -> None:
        self.states[thread_id].uploaded_files.extend(paths)

    async def send(self, thread_id: str, text: str) -> RunResult:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.message_error is not None:
            raise self.message_error
        return RunResult(events=[], interrupted=False, pending_action=None, final_text="Done")

    async def resume(self, thread_id: str, decision: object) -> RunResult:
        raise ThreadNotInterrupted("private service detail")

    async def get_state(self, thread_id: str) -> ThreadState:
        return self.states[thread_id]


@contextmanager
def api_context(
    tmp_path: Path, **overrides: object
) -> Iterator[tuple[TestClient, FakeService, Settings]]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    values: dict[str, object] = {
        "app_env": "test",
        "database_url": "sqlite+pysqlite:///:memory:",
        "kirana_api_key": "unit-script-key",
        "session_secret": "unit-session-secret-" * 3,
        "upload_dir": tmp_path / "uploads",
        "session_rate_limit": "1000/hour",
        "rate_limit": "1000/hour",
        "cors_origins": "http://localhost:5173",
        "groq_api_key": "",
        "langfuse_public_key": "",
        "langfuse_secret_key": "",
    }
    values.update(overrides)
    settings = Settings(_env_file=None, **values)
    fake = FakeService(factory)
    app = api_main.create_app(settings, service=fake, session_factory=factory)
    try:
        assert fake.is_ready is False
        with TestClient(app) as client:
            yield client, fake, settings
    finally:
        engine.dispose()


def new_thread(client: TestClient, headers: dict[str, str] | None = None) -> str:
    response = client.post("/threads", headers=headers or HEADERS)
    assert response.status_code == 200, response.text
    return response.json()["thread_id"]


def test_health_and_readiness_are_public_and_data_routes_require_auth(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/threads").status_code == 401
        readiness = client.get("/ready")
        assert readiness.status_code == 200 and readiness.json() == {"status": "ok"}
        assert client.get("/ready", headers=HEADERS).json() == {"status": "ok"}
        thread = new_thread(client)
        assert client.get(f"/threads/{thread}/state").status_code == 401


def test_readiness_database_failure_has_only_unavailable_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with api_context(tmp_path) as (client, _, _):
        check = MagicMock(side_effect=RuntimeError("private host credentials version details"))
        monkeypatch.setattr(api_main, "_check_database", check)
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}
        check.assert_called_once()


def test_readiness_requires_initialized_graph(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, fake, _):
        fake.is_ready = False
        response = client.get("/ready")
        assert response.status_code == 503 and response.json() == {"status": "unavailable"}


def test_readiness_deadline_uses_the_same_minimal_unavailable_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stalled_check(factory: object) -> None:
        time.sleep(0.1)

    with api_context(tmp_path, request_timeout_seconds=0.02) as (client, _, _):
        monkeypatch.setattr(api_main, "_check_database", stalled_check)
        response = client.get("/ready")
        assert response.status_code == 503 and response.json() == {"status": "unavailable"}


def test_public_readiness_has_its_own_per_ip_limit(tmp_path: Path) -> None:
    with api_context(tmp_path, rate_limit="1/hour") as (client, _, _):
        assert client.post("/threads", headers=HEADERS).status_code == 200
        assert client.post("/threads", headers=HEADERS).status_code == 429
        for _ in range(60):
            assert client.get("/ready").status_code == 200
        limited = client.get("/ready")
        assert limited.status_code == 429 and limited.json() == {"status": "unavailable"}
        with TestClient(client.app, client=("another-ip", 50001)) as other:
            response = other.get("/ready")
            assert response.status_code == 200 and response.json() == {"status": "ok"}
        assert client.post("/threads").status_code == 401


def test_wake_up_health_polls_do_not_consume_readiness_or_application_limits(
    tmp_path: Path,
) -> None:
    with api_context(tmp_path, rate_limit="1/hour") as (client, _, _):
        for _ in range(60):
            assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.post("/threads", headers=HEADERS).status_code == 200


def test_thread_routes_with_api_key(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        thread = new_thread(client)
        state = client.get(f"/threads/{thread}/state", headers=HEADERS)
        assert state.status_code == 200
        assert state.json()["invoices"] == [] and state.json()["route_history"] == []
        response = client.post(
            f"/threads/{thread}/messages", headers=HEADERS, json={"text": "Check invoices"}
        )
        assert response.status_code == 200 and response.json()["final_text"] == "Done"


def test_pdf_upload_uses_generated_names(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, fake, settings):
        thread = new_thread(client)
        response = client.post(
            f"/threads/{thread}/files",
            headers=HEADERS,
            files=[("files", ("original.pdf", b"%PDF-1.7\nexample", "application/pdf"))],
        )
        assert response.status_code == 200 and response.json() == {"files": 1}
        saved = Path(fake.states[thread].uploaded_files[0])
        assert saved.parent == (settings.upload_dir / thread).resolve()
        assert saved.suffix == ".pdf" and saved.name != "original.pdf"
        assert saved.read_bytes() == b"%PDF-1.7\nexample"
        state = client.get(f"/threads/{thread}/state", headers=HEADERS).json()
        assert str(settings.upload_dir) not in str(state)


@pytest.mark.parametrize(
    "filename,content",
    [
        ("bad.pdf", b"not a PDF"),
        ("../bad.pdf", b"%PDF-1.7"),
        ("..\\bad.pdf", b"%PDF-1.7"),
    ],
)
def test_invalid_upload_is_rejected(tmp_path: Path, filename: str, content: bytes) -> None:
    with api_context(tmp_path) as (client, fake, _):
        thread = new_thread(client)
        response = client.post(
            f"/threads/{thread}/files",
            headers=HEADERS,
            files=[("files", (filename, content, "application/pdf"))],
        )
        assert response.status_code == 400
        assert fake.states[thread].uploaded_files == []


def test_oversized_upload_is_rejected(tmp_path: Path) -> None:
    with api_context(tmp_path, upload_max_mb=1) as (client, _, _):
        thread = new_thread(client)
        response = client.post(
            f"/threads/{thread}/files",
            headers=HEADERS,
            files=[("files", ("big.pdf", b"%PDF-" + b"x" * (1024 * 1024)))],
        )
        assert response.status_code == 413


def test_upload_limit_counts_existing_files(tmp_path: Path) -> None:
    with api_context(tmp_path, upload_max_files=1) as (client, _, _):
        thread = new_thread(client)
        files = [("files", ("one.pdf", b"%PDF-1.7\ntext", "application/pdf"))]
        first = client.post(f"/threads/{thread}/files", headers=HEADERS, files=files)
        second = client.post(f"/threads/{thread}/files", headers=HEADERS, files=files)
        assert first.status_code == 200
        assert second.status_code == 400


def test_invalid_batch_does_not_leave_partial_files(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, fake, settings):
        thread = new_thread(client)
        response = client.post(
            f"/threads/{thread}/files",
            headers=HEADERS,
            files=[
                ("files", ("one.pdf", b"%PDF-1.7")),
                ("files", ("two.pdf", b"invalid")),
            ],
        )
        assert response.status_code == 400
        assert fake.states[thread].uploaded_files == []
        assert not list(settings.upload_dir.rglob("*.pdf"))


def test_resume_without_pending_action_returns_409(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        thread = new_thread(client)
        response = client.post(
            f"/threads/{thread}/resume", headers=HEADERS, json={"decision": "approve"}
        )
        assert response.status_code == 409 and "private" not in response.text


def test_request_deadline_returns_safe_504(tmp_path: Path) -> None:
    with api_context(tmp_path, request_timeout_seconds=0.05) as (client, fake, _):
        thread = new_thread(client)
        fake.delay = 0.2
        response = client.post(
            f"/threads/{thread}/messages", headers=HEADERS, json={"text": "Check invoices"}
        )
        assert response.status_code == 504


def test_provider_rate_limit_returns_429(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, fake, _):
        thread = new_thread(client)
        fake.message_error = LLMRateLimitError("private provider response")
        response = client.post(
            f"/threads/{thread}/messages", headers=HEADERS, json={"text": "Check invoices"}
        )
        assert response.status_code == 429
        assert response.json()["detail"] == "The AI service is busy, try again later"


def test_unexpected_error_hides_details_and_logs_request_id(tmp_path: Path) -> None:
    private = "private invoice gsk_secret_token supplier@example.test"
    with api_context(tmp_path) as (client, fake, _):
        thread = new_thread(client)
        fake.message_error = RuntimeError(private)
        with patch.object(api_main.logger, "exception") as logged:
            response = client.post(
                f"/threads/{thread}/messages", headers=HEADERS, json={"text": "private text"}
            )
        assert response.status_code == 500
        assert set(response.json()) == {"request_id"}
        assert response.headers["X-Request-ID"] == response.json()["request_id"]
        assert private not in response.text
        assert private not in str(logged.call_args)
        assert logged.call_args.kwargs["extra"]["request_id"] == response.json()["request_id"]


@pytest.mark.parametrize("text", ["", " ", "x" * 1001])
def test_message_validation(tmp_path: Path, text: str) -> None:
    with api_context(tmp_path) as (client, _, _):
        thread = new_thread(client)
        response = client.post(f"/threads/{thread}/messages", headers=HEADERS, json={"text": text})
        assert response.status_code == 422


def test_cors_allows_only_configured_origins(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
        assert client.options("/threads", headers=headers).status_code == 200
        headers["Origin"] = "https://untrusted.example"
        assert client.options("/threads", headers=headers).status_code == 400


def test_tracing_is_noop_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock(side_effect=AssertionError("No tracing client expected"))
    monkeypatch.setattr(tracing, "Langfuse", constructor)
    tracer = tracing.RequestTracer(
        Settings(_env_file=None, langfuse_public_key="", langfuse_secret_key="")
    )
    with tracer.trace("request-id", "thread-id"):
        pass
    tracer.close()
    constructor.assert_not_called()


def test_tracing_contains_only_safe_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    attributes = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(tracing, "Langfuse", constructor)
    monkeypatch.setattr(tracing, "propagate_attributes", attributes)
    tracer = tracing.RequestTracer(
        Settings(
            _env_file=None, langfuse_public_key="unit-public", langfuse_secret_key="unit-secret"
        )
    )
    with tracer.trace("request-id", "thread-id"):
        pass
    assert attributes.call_args.kwargs == {
        "session_id": "thread-id",
        "metadata": {"request_id": "request-id"},
    }
    span = constructor.return_value.start_as_current_observation.call_args.kwargs
    assert span["input"] is None and span["output"] is None


def test_windows_loop_factory_uses_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main.sys, "platform", "win32")
    loop = api_main.loop_factory()
    try:
        assert isinstance(loop, asyncio.SelectorEventLoop)
    finally:
        loop.close()


def test_api_entrypoint_selects_supported_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    run = MagicMock()
    monkeypatch.setattr(entrypoint.uvicorn, "run", run)
    entrypoint.main([])
    assert run.call_args.kwargs["loop"] == "kirana.api.main:loop_factory"
    assert run.call_args.kwargs["access_log"] is False

import asyncio
import logging
import re
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Protocol
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kirana.api.schemas import (
    FilesResponse,
    MessageRequest,
    MessageResponse,
    ReadinessResponse,
    SessionResponse,
    StateResponse,
    StatusResponse,
    ThreadResponse,
)
from kirana.api.security import Principal, authenticate, issue_session, rate_key
from kirana.budget import DeadlineExceeded
from kirana.config import Settings
from kirana.db.schema import Thread
from kirana.db.session import DatabaseStartupError, create_db_engine, retry_startup
from kirana.graph.service import (
    KiranaService,
    RunResult,
    ThreadInterrupted,
    ThreadNotFound,
    ThreadNotInterrupted,
    ThreadState,
)
from kirana.graph.state import ApprovalDecision
from kirana.llm import LLMRateLimitError
from kirana.logging_setup import setup_logging
from kirana.tracing import RequestTracer

logger = logging.getLogger(__name__)
Identity = Annotated[Principal, Depends(authenticate)]


class Service(Protocol):
    @property
    def is_ready(self) -> bool: ...
    async def initialize(self) -> None: ...
    async def aclose(self) -> None: ...
    async def start_thread(self, owner_sid: str = "scripts") -> str: ...
    async def add_files(self, thread_id: str, paths: list[str]) -> None: ...
    async def send(self, thread_id: str, text: str) -> RunResult: ...
    async def resume(self, thread_id: str, decision: ApprovalDecision) -> RunResult: ...
    async def get_state(self, thread_id: str) -> ThreadState: ...


def loop_factory() -> asyncio.AbstractEventLoop:
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()


def _unavailable(status_code: int = 503) -> JSONResponse:
    return JSONResponse(ReadinessResponse(status="unavailable").model_dump(), status_code)


class SafeRequestMiddleware:
    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        is_readiness = scope["method"] == "GET" and scope["path"] == "/ready"
        scope.setdefault("state", {})["request_id"] = request_id
        started = False

        async def send_response(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                ]
            await send(message)

        match = re.fullmatch(r"/threads/([0-9a-f]{32})/[^/]+", scope["path"])
        thread_id = match[1] if match else None
        tracer: RequestTracer = scope["app"].state.tracer
        if not scope["app"].state.startup_ready and scope["path"] == "/session":
            await JSONResponse({"detail": "Service is not ready"}, 503)(
                scope, receive, send_response
            )
            return
        try:
            with tracer.trace(request_id, thread_id):
                await asyncio.wait_for(
                    self.app(scope, receive, send_response),
                    timeout=self.settings.request_timeout_seconds,
                )
            return
        except (TimeoutError, DeadlineExceeded):
            response = (
                _unavailable()
                if is_readiness
                else JSONResponse({"detail": "Request timed out, try again later"}, 504)
            )
        except LLMRateLimitError:
            response = JSONResponse({"detail": "The AI service is busy, try again later"}, 429)
        except Exception as exc:
            logger.exception(
                "API request failed",
                extra={
                    "request_id": request_id,
                    "thread_id": scope["state"].get("thread_id"),
                    "node": "api",
                    "error_type": type(exc).__name__,
                },
            )
            response = (
                _unavailable() if is_readiness else JSONResponse({"request_id": request_id}, 500)
            )
        if not started:
            await response(scope, receive, send_response)


def _prepare_database(factory: Callable[[], Session]) -> None:
    with factory() as session:
        Thread.__table__.create(session.get_bind(), checkfirst=True)


def _owns_thread(factory: Callable[[], Session], thread_id: str, principal: Principal) -> bool:
    with factory() as session:
        thread = session.get(Thread, thread_id)
        return thread is not None and (
            principal.kind == "api_key" or thread.owner_sid == principal.sid
        )


def _check_database(factory: Callable[[], Session]) -> None:
    with factory() as session:
        session.execute(select(1))


def _write_files(directory: Path, contents: list[bytes]) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    try:
        for content in contents:
            path = directory / f"{uuid4().hex}.pdf"
            paths.append(str(path))
            with path.open("xb") as target:
                target.write(content)
    except BaseException:
        _remove_files(paths)
        raise
    return paths


def _remove_files(paths: list[str]) -> None:
    for path in paths:
        Path(path).unlink(missing_ok=True)


def create_app(
    settings: Settings | None = None,
    *,
    service: Service | None = None,
    session_factory: Callable[[], Session] | None = None,
) -> FastAPI:
    settings = settings or Settings()
    engine = None
    if session_factory is None:
        engine = create_db_engine(settings)
        session_factory = sessionmaker(engine, expire_on_commit=False)
    factory = session_factory
    service = service or KiranaService(settings, session_factory=factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level)
        for name in ("openai", "httpx", "httpcore", "sqlalchemy.engine"):
            logging.getLogger(name).setLevel(logging.WARNING)
        tracer = RequestTracer(settings)
        app.state.tracer = tracer
        app.state.startup_ready = False

        async def initialize() -> None:
            await asyncio.to_thread(_prepare_database, factory)
            await service.initialize()

        try:
            await asyncio.to_thread(settings.upload_dir.mkdir, parents=True, exist_ok=True)
            try:
                await retry_startup(initialize)
            except DatabaseStartupError as error:
                logger.exception(
                    "Database startup failed",
                    extra={"node": "startup", "error_type": type(error).__name__},
                )
            else:
                app.state.startup_ready = True
            yield
        finally:
            await service.aclose()
            await asyncio.to_thread(tracer.close)
            if engine is not None:
                await asyncio.to_thread(engine.dispose)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.service = service
    limiter = Limiter(key_func=rate_key)
    app.state.limiter = limiter
    limited = limiter.shared_limit(settings.rate_limit, scope="api")

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        if request.method == "GET" and request.url.path == "/ready":
            return _unavailable(429)
        return JSONResponse({"detail": "Too many requests, try again later"}, 429)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid request"}, 422)

    @app.exception_handler(ThreadNotFound)
    async def missing_thread(request: Request, exc: ThreadNotFound) -> JSONResponse:
        return JSONResponse({"detail": "Thread not found"}, 404)

    @app.exception_handler(ThreadNotInterrupted)
    @app.exception_handler(ThreadInterrupted)
    async def invalid_thread_state(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Thread is not ready for this operation"}, 409)

    async def owned_thread(thread_id: str, request: Request, principal: Identity) -> str:
        if not re.fullmatch(r"[0-9a-f]{32}", thread_id) or not await asyncio.to_thread(
            _owns_thread, factory, thread_id, principal
        ):
            raise HTTPException(404, "Thread not found")
        request.state.thread_id = thread_id
        return thread_id

    owned = Annotated[str, Depends(owned_thread)]

    @app.get("/health", response_model=StatusResponse)
    async def health() -> StatusResponse:
        return StatusResponse()

    @app.post("/session", response_model=SessionResponse)
    @limiter.limit(settings.session_rate_limit, key_func=get_remote_address)
    async def session(request: Request) -> SessionResponse:
        return issue_session(settings)

    @app.get("/ready", response_model=ReadinessResponse)
    @limiter.limit("60/minute", key_func=get_remote_address)
    async def ready(request: Request) -> ReadinessResponse | JSONResponse:
        if not app.state.startup_ready or not service.is_ready:
            return _unavailable()
        try:
            await asyncio.to_thread(_check_database, factory)
        except Exception:
            return _unavailable()
        return ReadinessResponse(status="ok")

    @app.post("/threads", response_model=ThreadResponse)
    @limited
    async def start_thread(request: Request, principal: Identity) -> ThreadResponse:
        return ThreadResponse(thread_id=await service.start_thread(owner_sid=principal.sid))

    @app.post("/threads/{thread_id}/files", response_model=FilesResponse)
    @limited
    async def files(request: Request, thread_id: owned, files: list[UploadFile]) -> FilesResponse:
        current = await service.get_state(thread_id)
        if len(current.uploaded_files) + len(files) > settings.upload_max_files:
            raise HTTPException(400, "Too many files for this thread")
        contents: list[bytes] = []
        for file in files:
            name = file.filename or ""
            if (
                not name
                or any(char in name for char in ("/", "\\", ":"))
                or any(ord(char) < 32 for char in name)
            ):
                raise HTTPException(400, "Invalid upload name")
            content = await file.read(settings.upload_max_mb * 1024 * 1024 + 1)
            if len(content) > settings.upload_max_mb * 1024 * 1024:
                raise HTTPException(413, "File is too large")
            if not content.startswith(b"%PDF-"):
                raise HTTPException(400, "Only PDF uploads are supported")
            contents.append(content)
        root = await asyncio.to_thread(settings.upload_dir.resolve)
        directory = await asyncio.to_thread((root / thread_id).resolve)
        if not directory.is_relative_to(root):
            raise HTTPException(400, "Invalid upload location")
        paths = await asyncio.to_thread(_write_files, directory, contents)
        try:
            await service.add_files(thread_id, paths)
        except BaseException:
            await asyncio.to_thread(_remove_files, paths)
            raise
        return FilesResponse(files=len(paths))

    @app.post("/threads/{thread_id}/messages", response_model=RunResult)
    @limited
    async def messages(request: Request, thread_id: owned, body: MessageRequest) -> RunResult:
        return await service.send(thread_id, body.text)

    @app.post("/threads/{thread_id}/resume", response_model=RunResult)
    @limited
    async def resume(request: Request, thread_id: owned, body: ApprovalDecision) -> RunResult:
        return await service.resume(thread_id, body)

    @app.get("/threads/{thread_id}/state", response_model=StateResponse)
    @limited
    async def state(request: Request, thread_id: owned) -> StateResponse:
        snapshot = await service.get_state(thread_id)
        return StateResponse(
            **snapshot.model_dump(exclude={"messages", "uploaded_files"}),
            messages=[
                MessageResponse(role=message.type, content=message.content)
                for message in snapshot.messages
                if message.type in ("human", "ai") and isinstance(message.content, str)
            ],
            file_count=len(snapshot.uploaded_files),
        )

    app.add_middleware(SafeRequestMiddleware, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
        expose_headers=["X-Request-ID"],
    )
    return app

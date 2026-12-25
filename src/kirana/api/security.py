from datetime import UTC, datetime, timedelta
from hmac import compare_digest
from typing import Literal
from uuid import uuid4

import jwt
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from kirana.api.schemas import SessionResponse
from kirana.config import Settings


class SessionClaims(BaseModel):
    sid: str = Field(pattern=r"^[0-9a-f]{32}$")
    iat: int
    exp: int


class Principal(BaseModel):
    kind: Literal["session", "api_key"]
    sid: str


def issue_session(settings: Settings, *, now: datetime | None = None) -> SessionResponse:
    secret = settings.session_secret.get_secret_value()
    if not secret.strip():
        raise HTTPException(503, "Session authentication is not configured")
    now = now or datetime.now(UTC)
    claims = SessionClaims(
        sid=uuid4().hex,
        iat=int(now.timestamp()),
        exp=int((now + timedelta(minutes=settings.session_ttl_minutes)).timestamp()),
    )
    return SessionResponse(
        token=jwt.encode(claims.model_dump(), secret, algorithm="HS256"),
        expires_in=settings.session_ttl_minutes * 60,
    )


def verify_token(token: str, settings: Settings) -> SessionClaims:
    secret = settings.session_secret.get_secret_value()
    if not secret.strip():
        raise jwt.InvalidTokenError("Session authentication is not configured")
    claims = jwt.decode(
        token, secret, algorithms=["HS256"], options={"require": ["sid", "iat", "exp"]}
    )
    try:
        return SessionClaims.model_validate(claims)
    except ValidationError:
        raise jwt.InvalidTokenError("Invalid session claims") from None


async def authenticate(request: Request) -> Principal:
    settings: Settings = request.app.state.settings
    expected = settings.kirana_api_key.get_secret_value()
    supplied = request.headers.get("X-API-Key", "")
    if expected and compare_digest(supplied.encode(), expected.encode()):
        principal = Principal(kind="api_key", sid="scripts")
    else:
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "Authentication required")
        try:
            claims = verify_token(token, settings)
        except jwt.InvalidTokenError:
            raise HTTPException(401, "Invalid or expired session") from None
        principal = Principal(kind="session", sid=claims.sid)
    request.state.principal = principal
    if not request.app.state.startup_ready:
        raise HTTPException(503, "Service is not ready")
    return principal


def rate_key(request: Request) -> str:
    principal: Principal | None = getattr(request.state, "principal", None)
    ip = request.client.host if request.client else "unknown"
    if principal is None:
        return f"anonymous:{ip}"
    return f"{principal.kind}:{principal.sid}:{ip}"

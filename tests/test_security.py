from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from test_api import HEADERS, api_context, new_thread

from kirana.api.security import issue_session, verify_token
from kirana.config import Settings


def session_settings() -> Settings:
    return Settings(
        _env_file=None, session_secret="unit-session-secret-" * 3, session_ttl_minutes=2
    )


def test_signed_session_token_and_expiry() -> None:
    settings = session_settings()
    issued = issue_session(settings)
    claims = verify_token(issued.token, settings)
    assert len(claims.sid) == 32 and issued.expires_in == 120
    assert claims.exp > int(datetime.now(UTC).timestamp())
    expired = issue_session(settings, now=datetime.now(UTC) - timedelta(minutes=3))
    with pytest.raises(jwt.ExpiredSignatureError):
        verify_token(expired.token, settings)


def test_tampered_token_is_rejected() -> None:
    settings = session_settings()
    token = issue_session(settings).token
    header, payload, signature = token.split(".")
    signature = ("A" if signature[0] != "A" else "B") + signature[1:]
    with pytest.raises(jwt.InvalidTokenError):
        verify_token(f"{header}.{payload}.{signature}", settings)


def test_sessions_cannot_access_each_others_threads(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        first = client.post("/session").json()["token"]
        second = client.post("/session").json()["token"]
        owner = {"Authorization": f"Bearer {first}"}
        other = {"Authorization": f"Bearer {second}"}
        thread = new_thread(client, owner)
        assert client.get(f"/threads/{thread}/state", headers=owner).status_code == 200
        assert client.get(f"/threads/{thread}/state", headers=other).status_code == 404
        assert (
            client.post(
                f"/threads/{thread}/messages", headers=other, json={"text": "Check invoices"}
            ).status_code
            == 404
        )
        assert client.get(f"/threads/{thread}/state", headers=HEADERS).status_code == 200


def test_api_key_path_requires_a_nonempty_matching_key(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        assert client.post("/threads", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/threads", headers={"X-API-Key": ""}).status_code == 401
        assert client.post("/threads", headers=HEADERS).status_code == 200


def test_session_issuance_is_rate_limited_per_ip(tmp_path: Path) -> None:
    with api_context(tmp_path, session_rate_limit="1/hour") as (client, _, _):
        assert client.post("/session").status_code == 200
        assert client.post("/session").status_code == 429


def test_invalid_bearer_is_rejected(tmp_path: Path) -> None:
    with api_context(tmp_path) as (client, _, _):
        response = client.post("/threads", headers={"Authorization": "Bearer invalid"})
        assert response.status_code == 401


def test_protected_rate_limit_is_per_session_and_ip(tmp_path: Path) -> None:
    with api_context(tmp_path, rate_limit="1/hour") as (client, _, _):
        first = client.post("/session").json()["token"]
        second = client.post("/session").json()["token"]
        owner = {"Authorization": f"Bearer {first}"}
        assert client.post("/threads", headers=owner).status_code == 200
        assert client.post("/threads", headers=owner).status_code == 429
        assert (
            client.post("/threads", headers={"Authorization": f"Bearer {second}"}).status_code
            == 200
        )

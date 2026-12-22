import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

import kirana
from kirana.config import Settings, get_settings
from kirana.logging_setup import JsonFormatter


def test_package_and_settings(settings: Settings) -> None:
    assert kirana.__name__ == "kirana"
    assert settings.app_env == "test"
    assert settings.max_steps == 12
    assert settings.kirana_api_key.get_secret_value() not in repr(settings)


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_STEPS", "7")
    assert Settings(_env_file=None).max_steps == 7


def test_settings_read_dotenv(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("MAX_STEPS=9\n", encoding="utf-8")
    assert Settings(_env_file=path).max_steps == 9


@pytest.mark.parametrize("missing", ["kirana_api_key", "session_secret"])
def test_production_requires_secrets(missing: str) -> None:
    values = dict(app_env="production", kirana_api_key="test-key", session_secret="test-session")
    values[missing] = ""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_settings_cached() -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()


def test_json_logging_redacts_exception_and_message() -> None:
    record = logging.LogRecord(
        "test", logging.ERROR, __file__, 1, "contact %s", ("shop@example.com",), None
    )
    try:
        raise ValueError("9876543210")
    except ValueError:
        import sys

        record.exc_info = sys.exc_info()
    record.request_id = "req-1"
    record.thread_id = "thread-1"
    record.node = "extractor"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["request_id"] == "req-1"
    assert payload["thread_id"] == "thread-1"
    assert payload["node"] == "extractor"
    assert payload["error_type"] == "ValueError"
    assert "Traceback" in payload["exc_info"]
    assert "9876543210" not in payload["exc_info"]
    assert "shop@example.com" not in payload["message"]
    assert payload["timestamp"]
    assert payload["level"] == "ERROR"
    assert payload["logger"] == "test"


def test_exception_logs_only_type_and_frames() -> None:
    sensitive = (
        "private invoice text 27ABCDE1234F1Z5 +91 98765 43210 "
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.signature"
    )
    record = logging.LogRecord("test", logging.ERROR, __file__, 1, "operation failed", (), None)
    try:
        raise ValueError(sensitive)
    except ValueError as error:
        record.exc_info = (type(error), error, error.__traceback__)
        assert error.__traceback__ is not None
        error_line = error.__traceback__.tb_lineno
    record.exc_text = sensitive
    record.stack_info = sensitive
    encoded = JsonFormatter().format(record)
    payload = json.loads(encoded)
    assert payload["error_type"] == "ValueError"
    assert "test_exception_logs_only_type_and_frames" in payload["exc_info"]
    assert Path(__file__).name in payload["exc_info"]
    assert str(error_line) in payload["exc_info"]
    for value in (sensitive, "private invoice text", "27ABCDE1234F1Z5", "98765", "eyJ"):
        assert value not in encoded
    assert "raise ValueError(sensitive)" not in encoded


def test_json_logging_allowlists_extras() -> None:
    extras = {
        "request_id": "req-1",
        "thread_id": "thread-1",
        "node": "supervisor",
        "route": "extractor",
        "status_code": 200,
        "error_type": "TimeoutError",
        "latency_ms": 12.5,
        "tokens": 120,
        "model": "test-model",
        "step_count": 2,
    }
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "completed", (), None)
    for name, value in extras.items():
        setattr(record, name, value)
    record.invoice_text = "private invoice text"
    record.api_key = "synthetic-secret"
    payload = json.loads(JsonFormatter().format(record))
    assert {name: payload.get(name) for name in extras} == extras
    assert set(payload) == {"timestamp", "level", "logger", "message"} | set(extras)


def test_json_logging_redacts_interpolated_message_and_extras() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.signature"
    record = logging.LogRecord(
        "test",
        logging.INFO,
        __file__,
        1,
        "%s %s %s",
        (jwt, "gsk_synthetic_key", "INV-1003.pdf"),
        None,
    )
    record.route = jwt
    encoded = JsonFormatter().format(record)
    for sensitive in (jwt, "gsk_synthetic_key", "INV-1003.pdf"):
        assert sensitive not in encoded
    assert json.loads(encoded)["message"].count("[REDACTED]") == 3

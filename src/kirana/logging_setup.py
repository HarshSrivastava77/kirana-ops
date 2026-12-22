import json
import logging
import re
from datetime import UTC, datetime
from traceback import walk_tb

_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]*){0,2}")
_API_KEY = re.compile(r"\bgsk_[A-Za-z0-9_-]+")
_PDF = re.compile(r"[^\s\"'<>:/\\|?*]+\.pdf\b", re.IGNORECASE)
_GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)(?:\+?91[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\w)")
_EXTRA_FIELDS = (
    "request_id",
    "thread_id",
    "node",
    "route",
    "status_code",
    "error_type",
    "latency_ms",
    "tokens",
    "model",
    "step_count",
)


def redact(value: str) -> str:
    for pattern in (_BEARER, _JWT, _API_KEY, _PDF, _GSTIN, _EMAIL, _PHONE):
        value = pattern.sub("[REDACTED]", value)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, str | int | float | None] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": redact(record.name),
            "message": redact(record.getMessage()),
        }
        for name in _EXTRA_FIELDS:
            value = getattr(record, name, None)
            if isinstance(value, str):
                payload[name] = redact(value)
            elif value is None or isinstance(value, (int, float)):
                payload[name] = value
        if record.exc_info:
            error_class = record.exc_info[0]
            payload["error_type"] = error_class.__name__ if error_class else None
            frames = (
                f'  File "{redact(frame.f_code.co_filename)}", line {line}, '
                f"in {redact(frame.f_code.co_name)}\n"
                for frame, line in walk_tb(record.exc_info[2])
            )
            payload["exc_info"] = "Traceback (most recent call last):\n" + "".join(frames)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)

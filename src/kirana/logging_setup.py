import json
import logging
import re
from datetime import UTC, datetime

_GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)(?:\+?91[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\w)")


def redact(value: str) -> str:
    for pattern in (_GSTIN, _EMAIL, _PHONE):
        value = pattern.sub("[REDACTED]", value)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, str | None] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": redact(record.name),
            "message": redact(record.getMessage()),
        }
        for name in ("request_id", "thread_id", "node"):
            value = getattr(record, name, None)
            payload[name] = redact(str(value)) if value is not None else None
        if record.exc_info:
            error_class = record.exc_info[0]
            payload["error_type"] = error_class.__name__ if error_class else None
            payload["exc_info"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)

from datetime import datetime, timezone
import json
import logging
import sys

from src.config import settings

_HANDLER_NAME = "hybrid_rag"


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON for production ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(payload, default=str)


def setup_logging(
    level: str | int = logging.INFO,
    json_logs: bool | None = None,
) -> None:
    """Configure root logging idempotently using app settings as defaults."""
    if json_logs is None:
        json_logs = settings.type.lower() == "production"

    root = logging.getLogger()
    root.setLevel(level)

    # Replace only our own handler so test harnesses (e.g. pytest caplog) stay intact.
    for existing in list(root.handlers):
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)

    handler = logging.StreamHandler(sys.stdout)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    root.addHandler(handler)

    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger, defaulting to the application name."""
    root = logging.getLogger()
    if not any(h.get_name() == _HANDLER_NAME for h in root.handlers):
        setup_logging()
    return logging.getLogger(name or settings.name)


logger = get_logger()

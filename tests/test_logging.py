import json
import logging

import pytest

from src.config import settings
from src.logging import _HANDLER_NAME, get_logger, logger, setup_logging


@pytest.fixture(scope="module", autouse=True)
def _restore_logging_after_module():
    yield
    setup_logging()


def test_json_logging_outputs_structured_record_and_exception(capsys):
    setup_logging(level="INFO", json_logs=True)
    log = get_logger("test.json")

    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("failed step %s", 1)

    line = capsys.readouterr().out.strip().splitlines()[-1]
    data = json.loads(line)
    assert data["level"] == "ERROR"
    assert data["logger"] == "test.json"
    assert data["message"] == "failed step 1"
    assert "ValueError: boom" in data["exc_info"]
    assert data["timestamp"]


def test_plain_logging_respects_level(capsys):
    setup_logging(level="DEBUG", json_logs=False)
    log = get_logger("test.plain")
    log.debug("debug details")

    out = capsys.readouterr().out
    assert "| DEBUG | test.plain | debug details" in out


def test_setup_logging_is_idempotent_and_preserves_caplog(caplog):
    setup_logging(level="INFO", json_logs=True)
    setup_logging(level="INFO", json_logs=True)

    handlers = [h for h in logging.getLogger().handlers if h.get_name() == _HANDLER_NAME]
    assert len(handlers) == 1

    with caplog.at_level(logging.INFO):
        logger.info("hello hybrid rag")

    assert logger.name == settings.name
    assert "hello hybrid rag" in caplog.text


def test_setup_logging_defaults_to_info(monkeypatch):
    monkeypatch.setattr(settings, "type", "development")
    setup_logging()
    assert logging.getLogger().level == logging.INFO

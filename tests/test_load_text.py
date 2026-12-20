from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.ingestion import load_text


@pytest.mark.parametrize("bad_input", ["", "   ", None])
def test_text_loader_rejects_empty_input(bad_input):
    with pytest.raises(ValueError, match="Text file path is required"):
        load_text.text_loader(bad_input)


def test_text_loader_raises_for_missing_file():
    with pytest.raises(FileNotFoundError):
        load_text.text_loader(Path("definitely_missing_file_12345.txt"))


def test_text_loader_loads_utf8_file():
    sample = Path(__file__).with_name("_sample_text_test.txt")
    sample.write_text("hello hybrid-rag — café", encoding="utf-8")
    try:
        docs = load_text.text_loader(sample)
        assert len(docs) == 1
        assert docs[0].page_content == "hello hybrid-rag — café"
        assert docs[0].metadata["source"] == str(sample)
    finally:
        sample.unlink(missing_ok=True)


def test_text_loader_reraises_loader_errors(monkeypatch):
    existing_file = Path(__file__).resolve()
    mock_loader = MagicMock()
    mock_loader.load.side_effect = RuntimeError("read error")
    monkeypatch.setattr(load_text, "TextLoader", MagicMock(return_value=mock_loader))

    with pytest.raises(RuntimeError, match="read error"):
        load_text.text_loader(existing_file)

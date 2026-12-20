from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document
import pytest

from src.ingestion import load_pdf


@pytest.mark.parametrize("bad_input", ["", "   ", None])
def test_pdf_loader_rejects_empty_input(bad_input):
    with pytest.raises(ValueError, match="PDF path or URL is required"):
        load_pdf.pdf_loader(bad_input)


def test_pdf_loader_raises_for_missing_local_file():
    with pytest.raises(FileNotFoundError):
        load_pdf.pdf_loader(Path("definitely_missing_file_12345.pdf"))


def test_pdf_loader_loads_existing_local_file(monkeypatch):
    existing_file = Path(__file__).resolve()
    expected = [Document(page_content="hello", metadata={"page": 0})]

    mock_loader = MagicMock()
    mock_loader.load.return_value = expected
    mock_cls = MagicMock(return_value=mock_loader)
    monkeypatch.setattr(load_pdf, "PyPDFLoader", mock_cls)

    result = load_pdf.pdf_loader(existing_file)

    assert result == expected
    mock_cls.assert_called_once_with(str(existing_file))
    mock_loader.load.assert_called_once_with()


def test_pdf_loader_allows_remote_url_and_reraises_loader_errors(monkeypatch):
    mock_loader = MagicMock()
    mock_loader.load.side_effect = RuntimeError("parse error")
    mock_cls = MagicMock(return_value=mock_loader)
    monkeypatch.setattr(load_pdf, "PyPDFLoader", mock_cls)

    with pytest.raises(RuntimeError, match="parse error"):
        load_pdf.pdf_loader("https://example.com/sample.pdf")

    mock_cls.assert_called_once_with("https://example.com/sample.pdf")

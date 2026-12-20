from pathlib import Path

from langchain_core.documents import Document
import pytest

from src.ingestion import smart_processor


@pytest.mark.parametrize("bad_input", ["", "   ", None])
def test_smart_processor_rejects_empty_input(bad_input):
    with pytest.raises(ValueError, match="File path or URL is required"):
        smart_processor.smart_processor(bad_input)


@pytest.mark.parametrize("bad_file", ["data.csv", "README", "https://example.com/archive.zip"])
def test_smart_processor_rejects_unsupported_file_type(bad_file):
    with pytest.raises(ValueError, match="Unsupported file type"):
        smart_processor.smart_processor(bad_file)


def test_smart_processor_chunks_text_file_end_to_end():
    sample = Path(__file__).with_name("_sample_smart_test.txt")
    sample.write_text("word " * 300, encoding="utf-8")
    try:
        chunks = smart_processor.smart_processor(sample)
        assert len(chunks) > 1
        assert all(isinstance(c, Document) for c in chunks)
        assert chunks[0].metadata["source"] == str(sample)
    finally:
        sample.unlink(missing_ok=True)


def test_smart_processor_routes_remote_pdf_url_and_reraises(monkeypatch):
    def fake_pdf_loader(url):
        return [Document(page_content="alpha " * 250, metadata={"source": url})]

    monkeypatch.setitem(smart_processor._LOADERS, ".pdf", fake_pdf_loader)

    chunks = smart_processor.smart_processor("https://example.com/doc.PDF?dl=1")
    assert len(chunks) > 1
    assert chunks[0].metadata["source"] == "https://example.com/doc.PDF?dl=1"


def test_smart_processor_reraises_loader_failure(monkeypatch):
    def failing_loader(url):
        raise FileNotFoundError(url)

    monkeypatch.setitem(smart_processor._LOADERS, ".pdf", failing_loader)

    with pytest.raises(FileNotFoundError):
        smart_processor.smart_processor("missing.pdf")


def test_smart_processor_rejects_blank_and_corrupt_pdfs(monkeypatch):
    from pypdf.errors import PdfReadError

    monkeypatch.setitem(
        smart_processor._LOADERS,
        ".pdf",
        lambda url: [Document(page_content="   \n  ")],
    )
    with pytest.raises(ValueError, match="No extractable text found"):
        smart_processor.smart_processor("scanned.pdf")

    def corrupt_loader(url):
        raise PdfReadError("EOF marker not found")

    monkeypatch.setitem(smart_processor._LOADERS, ".pdf", corrupt_loader)
    with pytest.raises(ValueError, match="Invalid or unreadable PDF"):
        smart_processor.smart_processor("corrupt.pdf")

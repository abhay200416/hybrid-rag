from pathlib import Path
from urllib.parse import urlparse

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.logging import get_logger

logger = get_logger(__name__)


def pdf_loader(url: str | Path) -> list[Document]:
    """Load PDF pages as LangChain documents from a local path or URL."""
    if not url or (isinstance(url, str) and not url.strip()):
        logger.error("PDF path or URL is missing")
        raise ValueError("PDF path or URL is required")

    parsed = urlparse(str(url))
    is_remote = not isinstance(url, Path) and bool(parsed.scheme and parsed.netloc)
    if not is_remote and not Path(url).expanduser().is_file():
        logger.error("PDF file does not exist: %s", url)
        raise FileNotFoundError(f"PDF file not found: {url}")

    try:
        loader = PyPDFLoader(str(url))
        documents = loader.load()
        logger.info("Loaded %d page(s) from %s", len(documents), url)
        return documents
    except Exception:
        logger.exception("Failed to load PDF from %s", url)
        raise

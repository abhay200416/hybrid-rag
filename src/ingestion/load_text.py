from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from src.logging import get_logger

logger = get_logger(__name__)


def text_loader(url: str | Path) -> list[Document]:
    """Load text content as LangChain documents from a local file path."""
    if not url or (isinstance(url, str) and not url.strip()):
        logger.error("Text file path is missing")
        raise ValueError("Text file path is required")

    path = Path(url).expanduser()
    if not path.is_file():
        logger.error("Text file does not exist: %s", url)
        raise FileNotFoundError(f"Text file not found: {url}")

    try:
        loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
        documents = loader.load()
        logger.info("Loaded %d document(s) from %s", len(documents), path)
        return documents
    except Exception:
        logger.exception("Failed to load text file from %s", url)
        raise

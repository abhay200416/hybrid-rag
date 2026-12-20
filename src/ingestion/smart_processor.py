from pathlib import Path
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf.errors import PyPdfError

from src.config import settings
from src.ingestion.load_pdf import pdf_loader
from src.ingestion.load_text import text_loader
from src.logging import get_logger

logger = get_logger(__name__)

_LOADERS = {
    ".pdf": pdf_loader,
    ".txt": text_loader,
}


def smart_processor(url: str | Path) -> list[Document]:
    """Load and chunk a PDF or text file from a local path or PDF URL."""
    if not url or (isinstance(url, str) and not url.strip()):
        logger.error("File path or URL is missing")
        raise ValueError("File path or URL is required")

    parsed = urlparse(str(url))
    is_remote = not isinstance(url, Path) and bool(parsed.scheme and parsed.netloc)
    file_type = Path(parsed.path if is_remote else url).suffix.lower()

    loader = _LOADERS.get(file_type)
    if loader is None:
        logger.warning("Unsupported file type %s for %s", file_type or "<none>", url)
        raise ValueError(
            f"Unsupported file type: {file_type or '<none>'}. Supported types: .pdf, .txt"
        )

    try:
        documents = loader(url)
        if not documents:
            logger.warning("No documents found in %s", url)
            raise ValueError(f"No documents found in {url}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunking_size,
            chunk_overlap=settings.chunking_overlap,
        )
        chunks = [
            c
            for c in splitter.split_documents(documents)
            if c.page_content and c.page_content.strip()
        ]
        if not chunks:
            logger.warning("No extractable text found in %s", url)
            raise ValueError(f"No extractable text found in {url}")

        logger.info("Split %s into %d chunk(s)", url, len(chunks))
        return chunks
    except PyPdfError as exc:
        logger.warning("Invalid or corrupted PDF %s: %s", url, exc)
        raise ValueError(f"Invalid or unreadable PDF file: {exc}") from exc
    except Exception:
        logger.exception("Failed to process and chunk %s", url)
        raise

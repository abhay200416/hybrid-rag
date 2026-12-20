from collections.abc import Iterator
import re
import time
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
import requests

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)

_EMBED_BATCH_SIZE = 100
_MAX_RATE_LIMIT_RETRIES = 2
_DEFAULT_RETRY_DELAY = 45.0
_MAX_RETRY_DELAY = 65.0
_NVIDIA_COOLDOWN_SECONDS = 300.0
_DEFAULT_GOOGLE_EMBEDDING_MODEL = "models/gemini-embedding-001"
_DEFAULT_HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_RETRY_SECONDS_RE = re.compile(
    r"(?:retry(?:\s*delay|\s+in)?['\":\s]+)(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)
_UPSTREAM_ERROR_MARKERS = (
    "DEGRADED FUNCTION",
    "INTEGRATE.API.NVIDIA.COM",
    "READ TIMED OUT",
    "[400] BAD REQUEST",
    "[404] NOT FOUND",
    "[410] GONE",
    "[500]",
    "[502]",
    "[503]",
    "[504]",
)

# shortcut: process-local cooldown avoids repeating 60s NVIDIA read timeouts on consecutive uploads
_nvidia_unhealthy_until = 0.0


class EmbeddingRateLimitError(RuntimeError):
    """Raised when the upstream embedding API rejects requests after rate-limit retries."""

    def __init__(self, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def _is_rate_limit_error(exc: BaseException) -> bool:
    for cur in _iter_exception_chain(exc):
        text = str(cur).upper()
        if "429" in text or "RESOURCE_EXHAUSTED" in text:
            return True
    return False


def _is_upstream_embedding_error(exc: BaseException) -> bool:
    for cur in _iter_exception_chain(exc):
        if isinstance(cur, (ConnectionError, TimeoutError, requests.exceptions.RequestException)):
            return True
        text = str(cur).upper()
        if any(marker in text for marker in _UPSTREAM_ERROR_MARKERS):
            return True
    return False


def _extract_retry_delay(exc: BaseException) -> float | None:
    for cur in _iter_exception_chain(exc):
        match = _RETRY_SECONDS_RE.search(str(cur))
        if match:
            return float(match.group(1))
    return None


def _is_zero_quota_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "'quotavalue': '0'" in text or "limit: 0" in text


def _run_with_rate_limit_retry(fn, *args, **kwargs):
    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                raise

            raw_delay = _extract_retry_delay(exc)
            retry_after = int(min(max((raw_delay or _DEFAULT_RETRY_DELAY) + 1.0, 5.0), _MAX_RETRY_DELAY))
            if _is_zero_quota_error(exc) or attempt >= _MAX_RATE_LIMIT_RETRIES:
                raise EmbeddingRateLimitError(
                    f"Embedding API quota/rate limit exceeded. Retry in ~{retry_after}s or reduce document size / upgrade API tier.",
                    retry_after=retry_after,
                ) from exc

            logger.warning(
                "Embedding API rate limit hit; waiting %ds before retry (%d/%d)",
                retry_after,
                attempt + 1,
                _MAX_RATE_LIMIT_RETRIES,
            )
            time.sleep(retry_after)


def _fallback_embeddings() -> list[tuple[str, Any]]:
    candidates: list[tuple[str, Any]] = []
    if settings.google_api_key.strip():
        candidates.append(
            (
                f"GoogleGenerativeAIEmbeddings({_DEFAULT_GOOGLE_EMBEDDING_MODEL})",
                lambda: GoogleGenerativeAIEmbeddings(
                    model=_DEFAULT_GOOGLE_EMBEDDING_MODEL,
                    google_api_key=settings.google_api_key,
                ),
            )
        )
    candidates.append(
        (
            f"HuggingFaceEmbeddings({_DEFAULT_HF_EMBEDDING_MODEL})",
            lambda: HuggingFaceEmbeddings(model_name=_DEFAULT_HF_EMBEDDING_MODEL),
        )
    )
    return candidates


def get_embeddings() -> Any:
    """Create the configured NVIDIA embeddings client, or a healthy fallback during cooldown."""
    if _nvidia_unhealthy_until > time.monotonic() and settings.google_api_key.strip():
        logger.warning("Using Google embeddings fallback while NVIDIA endpoint is in cooldown")
        return GoogleGenerativeAIEmbeddings(
            model=_DEFAULT_GOOGLE_EMBEDDING_MODEL,
            google_api_key=settings.google_api_key,
        )
    if not settings.nvidia_embedding_model.strip():
        raise ValueError("nvidia_embedding_model must be configured")
    if not settings.nvidia_api_key.strip():
        raise ValueError("nvidia_api_key is required when nvidia_embedding_model is configured")
    return NVIDIAEmbeddings(
        api_key=settings.nvidia_api_key,
        model=settings.nvidia_embedding_model,
    )


def _index_with_embeddings(chunks: list[Document], embeddings: Any) -> FAISS:
    total = len(chunks)
    first_batch = chunks[:_EMBED_BATCH_SIZE]
    faiss_vectorstore = _run_with_rate_limit_retry(
        FAISS.from_documents, first_batch, embeddings
    )

    # Embed in batches of 100 and index remaining batches incrementally with progress logs.
    total_batches = (total + _EMBED_BATCH_SIZE - 1) // _EMBED_BATCH_SIZE
    for batch_num, start in enumerate(range(_EMBED_BATCH_SIZE, total, _EMBED_BATCH_SIZE), start=2):
        batch = chunks[start : start + _EMBED_BATCH_SIZE]
        _run_with_rate_limit_retry(faiss_vectorstore.add_documents, batch)
        if batch_num % 5 == 0 or batch_num == total_batches:
            logger.info("Indexed embedding batch %d/%d", batch_num, total_batches)

    logger.info("Embedded and stored %d chunk(s) in FAISS", total)
    return faiss_vectorstore


def vector_store(chunks: list[Document]) -> FAISS:
    """Embed document chunks and store them in a FAISS vector store."""
    global _nvidia_unhealthy_until

    valid_chunks = [c for c in (chunks or []) if c.page_content and c.page_content.strip()]
    if not valid_chunks:
        logger.error("No non-empty document chunks provided to vector_store")
        raise ValueError("chunks must not be empty")

    try:
        embeddings = get_embeddings()
        try:
            return _index_with_embeddings(valid_chunks, embeddings)
        except Exception as primary_exc:
            if not _is_upstream_embedding_error(primary_exc):
                raise

            if isinstance(embeddings, NVIDIAEmbeddings):
                _nvidia_unhealthy_until = time.monotonic() + _NVIDIA_COOLDOWN_SECONDS

            last_exc: Exception = primary_exc
            for label, build_fallback in _fallback_embeddings():
                logger.warning(
                    "Primary embedding provider failed (%s); falling back to %s",
                    primary_exc,
                    label,
                )
                try:
                    return _index_with_embeddings(valid_chunks, build_fallback())
                except Exception as fb_exc:
                    last_exc = fb_exc
                    if not (_is_upstream_embedding_error(fb_exc) or isinstance(fb_exc, EmbeddingRateLimitError)):
                        raise
            raise last_exc
    except Exception:
        logger.exception("Failed to embed and store chunks in FAISS")
        raise

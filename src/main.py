from collections import deque
from pathlib import Path
import tempfile
from threading import Lock
import time
from typing import Annotated, Any, NamedTuple

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from pydantic import BaseModel, StringConstraints
import requests

from src.ceching import corpus_fingerprint, get_cached_answer, set_cached_answer
from src.config import settings
from src.generation import agent
from src.ingestion.embedding import EmbeddingRateLimitError, vector_store
from src.ingestion.retrieve import retriever
from src.ingestion.smart_processor import smart_processor
from src.logging import get_logger

logger = get_logger(__name__)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_ALLOWED_UPLOAD_TYPES = {".pdf", ".txt"}
_RATE_LIMIT = 30
_RATE_WINDOW_SECONDS = 60

# shortcut: single-process in-memory rate limit, move to Redis counters for multi-worker deployments
_rate_lock = Lock()
_rate_buckets: dict[str, deque[float]] = {}


def _rate_limit(request: Request) -> None:
    """Enforce a sliding-window limit of 30 requests per minute per client IP."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - _RATE_WINDOW_SECONDS

    with _rate_lock:
        if len(_rate_buckets) > 1024:
            stale = [ip for ip, q in _rate_buckets.items() if not q or q[-1] <= cutoff]
            for ip in stale:
                del _rate_buckets[ip]

        timestamps = _rate_buckets.setdefault(client_ip, deque())
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

        if len(timestamps) >= _RATE_LIMIT:
            retry_after = max(1, int(timestamps[0] + _RATE_WINDOW_SECONDS - now) + 1)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Maximum 30 requests per minute.",
                headers={"Retry-After": str(retry_after)},
            )

        timestamps.append(now)


class _RagIndex(NamedTuple):
    chunks: list[Document]
    faiss_store: FAISS
    fingerprint: str = ""


app = FastAPI(
    title=settings.name,
    version=settings.version,
    dependencies=[Depends(_rate_limit)],
)
# shortcut: single in-memory index per process, move to persistent store for multi-worker or multi-tenant use
app.state.rag_index = None


class IngestRequest(BaseModel):
    source: NonEmptyStr


class IngestResponse(BaseModel):
    source: str
    chunks_count: int


class QueryRequest(BaseModel):
    query: NonEmptyStr


class SourceDocument(BaseModel):
    content: str
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceDocument]


@app.exception_handler(FileNotFoundError)
def _not_found_handler(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(ValueError)
def _value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _upstream_error_response(exc: BaseException) -> JSONResponse | None:
    """Map upstream rate-limit and AI provider/network failures to clear HTTP errors."""
    if isinstance(exc, EmbeddingRateLimitError):
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        return JSONResponse(status_code=429, content={"detail": str(exc)}, headers=headers)

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = str(cur).upper()
        if "429" in text or "RESOURCE_EXHAUSTED" in text:
            return JSONResponse(
                status_code=429,
                content={"detail": "Upstream AI provider rate limit exceeded. Please retry shortly."},
            )
        cls_name = type(cur).__name__
        raw_text = str(cur)
        if (
            "GoogleGenerativeAI" in cls_name
            or "ClientError" in cls_name
            or "APIError" in cls_name
            or "GroqError" in cls_name
            or isinstance(cur, (ConnectionError, TimeoutError, requests.exceptions.RequestException))
            or "DEGRADED function" in raw_text
            or "integrate.api.nvidia.com" in raw_text
        ):
            return JSONResponse(
                status_code=502,
                content={"detail": f"Upstream service error ({cls_name}): check API key, model config, or connectivity."},
            )
        cur = cur.__cause__ or cur.__context__
    return None


@app.exception_handler(Exception)
def _server_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    mapped = _upstream_error_response(exc)
    if mapped is not None:
        return mapped
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _index_source(source: str | Path, display_source: str | None = None) -> int:
    """Load, chunk, embed, and store documents for subsequent RAG queries."""
    chunks = smart_processor(source)
    if display_source is not None:
        for chunk in chunks:
            chunk.metadata["source"] = display_source
    faiss_store = vector_store(chunks)
    app.state.rag_index = _RagIndex(
        chunks=chunks,
        faiss_store=faiss_store,
        fingerprint=corpus_fingerprint(chunks),
    )
    return len(chunks)

@app.get("/")
def root():
    return {"message": "Welcome to the Hybrid RAG API"}

@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok", "name": settings.name, "version": settings.version}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    """Ingest a PDF or text document from a local path or PDF URL."""
    chunks_count = _index_source(request.source)
    return IngestResponse(source=request.source, chunks_count=chunks_count)


@app.post("/upload", response_model=IngestResponse)
def upload_file(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and ingest a PDF or text file into the hybrid RAG index."""
    tmp_path: Path | None = None
    try:
        filename = Path(file.filename or "").name
        suffix = Path(filename).suffix.lower()
        if suffix not in _ALLOWED_UPLOAD_TYPES:
            raise ValueError(
                f"Unsupported file type: {suffix or '<none>'}. Supported types: .pdf, .txt"
            )

        content = file.file.read()
        if not content:
            raise ValueError("Uploaded file is empty")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        chunks_count = _index_source(tmp_path, display_source=filename)
        return IngestResponse(source=filename, chunks_count=chunks_count)
    finally:
        file.file.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest) -> QueryResponse:
    """Retrieve relevant document chunks and generate a grounded answer."""
    index: _RagIndex | None = app.state.rag_index
    if index is None:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. Upload a file via /upload or ingest a source via /ingest first.",
        )

    cached = get_cached_answer(request.query, index.fingerprint)
    if cached is not None:
        return QueryResponse(
            query=request.query,
            answer=cached["answer"],
            sources=[SourceDocument(**src) for src in cached["sources"]],
        )

    docs = retriever(request.query, index.chunks, faiss_store=index.faiss_store)
    if not docs:
        return QueryResponse(
            query=request.query,
            answer="I didn't find enough information in the documents.",
            sources=[],
        )

    answer = agent(request.query, docs)
    sources = [SourceDocument(content=doc.page_content, metadata=doc.metadata) for doc in docs]
    set_cached_answer(
        request.query,
        index.fingerprint,
        answer=answer,
        sources=[src.model_dump() for src in sources],
    )
    return QueryResponse(query=request.query, answer=answer, sources=sources)

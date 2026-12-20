import hashlib
import json
from typing import Any

from langchain_core.documents import Document
from redis import Redis
from redis.exceptions import RedisError

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)

CACHE_TTL_SECONDS = 48 * 60 * 60  # 48 hours

_client_state: dict[str, Any] = {"url": None, "client": None}


def corpus_fingerprint(chunks: list[Document]) -> str:
    """Return a deterministic SHA-256 digest for the active document chunks."""
    hasher = hashlib.sha256()
    for chunk in chunks:
        payload = json.dumps(
            {"content": chunk.page_content, "metadata": chunk.metadata},
            sort_keys=True,
            default=str,
        )
        hasher.update(payload.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _cache_key(query: str, corpus_hash: str) -> str:
    normalized = " ".join(query.strip().split())
    digest = hashlib.sha256(f"{corpus_hash}:{normalized}".encode("utf-8")).hexdigest()
    return f"{settings.name}:rag:{digest}"


def _get_client() -> Redis | None:
    url = settings.redis_url.strip()
    if not url:
        return None
    if _client_state["url"] != url or _client_state["client"] is None:
        _client_state["client"] = Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        _client_state["url"] = url
    return _client_state["client"]


def get_cached_answer(query: str, corpus_hash: str) -> dict[str, Any] | None:
    """Fetch a cached RAG answer for (query, corpus_hash), or None on miss/error."""
    if not query or not query.strip() or not corpus_hash:
        return None

    client = _get_client()
    if client is None:
        return None

    key = _cache_key(query, corpus_hash)
    try:
        raw = client.get(key)
        if not raw:
            return None
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("answer"), str)
            or not isinstance(data.get("sources"), list)
        ):
            logger.warning("Ignoring malformed cache entry for key %s", key)
            return None
        logger.info("Redis cache hit for key %s", key)
        return data
    except (RedisError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Redis cache read failed for key %s: %s", key, exc)
        return None


def set_cached_answer(
    query: str,
    corpus_hash: str,
    *,
    answer: str,
    sources: list[dict[str, Any]],
    ttl_seconds: int = CACHE_TTL_SECONDS,
) -> bool:
    """Store a RAG answer in Redis for 48 hours (172800 seconds) by default."""
    if not query or not query.strip() or not corpus_hash or ttl_seconds <= 0:
        return False

    client = _get_client()
    if client is None:
        return False

    key = _cache_key(query, corpus_hash)
    try:
        payload = json.dumps({"answer": answer, "sources": sources}, default=str)
        client.set(key, payload, ex=ttl_seconds)
        logger.info("Cached RAG response at key %s (ttl=%ds)", key, ttl_seconds)
        return True
    except (RedisError, TypeError, ValueError) as exc:
        logger.warning("Redis cache write failed for key %s: %s", key, exc)
        return False

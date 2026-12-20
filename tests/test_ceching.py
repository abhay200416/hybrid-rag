from unittest.mock import MagicMock

from langchain_core.documents import Document
import pytest
from redis.exceptions import RedisError

from src import ceching


@pytest.fixture(autouse=True)
def _reset_redis_client():
    ceching._client_state["url"] = None
    ceching._client_state["client"] = None
    yield
    ceching._client_state["url"] = None
    ceching._client_state["client"] = None


def test_cache_ttl_is_48_hours():
    assert ceching.CACHE_TTL_SECONDS == 48 * 60 * 60 == 172800


def test_corpus_fingerprint_tracks_content_and_metadata():
    d1 = [Document(page_content="alpha", metadata={"source": "a.txt"})]
    d2 = [Document(page_content="alpha", metadata={"source": "a.txt"})]
    d3 = [Document(page_content="beta", metadata={"source": "a.txt"})]
    d4 = [Document(page_content="alpha", metadata={"source": "b.txt"})]

    assert ceching.corpus_fingerprint(d1) == ceching.corpus_fingerprint(d2)
    assert ceching.corpus_fingerprint(d1) != ceching.corpus_fingerprint(d3)
    assert ceching.corpus_fingerprint(d1) != ceching.corpus_fingerprint(d4)


def test_cache_noops_when_redis_url_empty(monkeypatch):
    monkeypatch.setattr(ceching.settings, "redis_url", "")
    mock_from_url = MagicMock()
    monkeypatch.setattr(ceching.Redis, "from_url", mock_from_url)

    assert ceching.get_cached_answer("hello", "abc") is None
    assert (
        ceching.set_cached_answer("hello", "abc", answer="world", sources=[]) is False
    )
    mock_from_url.assert_not_called()


def test_cache_roundtrip_with_48h_ttl_and_whitespace_normalization(monkeypatch):
    store: dict[str, tuple[str, int]] = {}

    class _FakeRedis:
        def get(self, key: str):
            item = store.get(key)
            return item[0] if item else None

        def set(self, key: str, value: str, ex: int):
            store[key] = (value, ex)

    monkeypatch.setattr(ceching.settings, "redis_url", "redis://localhost:6379/0")
    monkeypatch.setattr(ceching.Redis, "from_url", MagicMock(return_value=_FakeRedis()))

    ok = ceching.set_cached_answer(
        "What is RAG?",
        "corpus-1",
        answer="Retrieval-Augmented Generation",
        sources=[{"content": "RAG doc", "metadata": {"source": "rag.txt"}}],
    )
    assert ok is True
    assert len(store) == 1
    _, ttl = next(iter(store.values()))
    assert ttl == 48 * 60 * 60

    hit = ceching.get_cached_answer("  What   is   RAG? ", "corpus-1")
    assert hit == {
        "answer": "Retrieval-Augmented Generation",
        "sources": [{"content": "RAG doc", "metadata": {"source": "rag.txt"}}],
    }
    assert ceching.get_cached_answer("What is RAG?", "corpus-2") is None


def test_cache_fails_open_on_redis_or_json_errors(monkeypatch):
    bad_client = MagicMock()
    bad_client.get.side_effect = RedisError("connection refused")
    bad_client.set.side_effect = RedisError("connection refused")

    monkeypatch.setattr(ceching.settings, "redis_url", "redis://localhost:6379/0")
    monkeypatch.setattr(ceching.Redis, "from_url", MagicMock(return_value=bad_client))

    assert ceching.get_cached_answer("hello", "abc") is None
    assert (
        ceching.set_cached_answer("hello", "abc", answer="world", sources=[]) is False
    )

    bad_client.get.side_effect = None
    bad_client.get.return_value = "{not-valid-json"
    assert ceching.get_cached_answer("hello", "abc") is None

    bad_client.get.return_value = '{"answer": 123, "sources": "bad"}'
    assert ceching.get_cached_answer("hello", "abc") is None

from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.documents import Document
import pytest
import requests

import src.ceching as ceching
import src.main as main

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_index(monkeypatch):
    monkeypatch.setattr(ceching.settings, "redis_url", "")
    ceching._client_state["url"] = None
    ceching._client_state["client"] = None
    main.app.state.rag_index = None
    main._rate_buckets.clear()
    yield
    main.app.state.rag_index = None
    main._rate_buckets.clear()


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


@pytest.mark.parametrize("bad_source", ["", "   "])
def test_ingest_rejects_blank_source(bad_source):
    res = client.post("/ingest", json={"source": bad_source})
    assert res.status_code == 422


def test_ingest_and_query_reuse_index(monkeypatch):
    chunks = [Document(page_content="Hybrid RAG combines BM25 and FAISS.", metadata={"page": 1})]
    fake_store = MagicMock()

    mock_proc = MagicMock(return_value=chunks)
    mock_vs = MagicMock(return_value=fake_store)
    mock_ret = MagicMock(return_value=chunks)
    mock_agent = MagicMock(return_value="It combines BM25 and FAISS.")

    monkeypatch.setattr(main, "smart_processor", mock_proc)
    monkeypatch.setattr(main, "vector_store", mock_vs)
    monkeypatch.setattr(main, "retriever", mock_ret)
    monkeypatch.setattr(main, "agent", mock_agent)

    ingest_res = client.post("/ingest", json={"source": "  notes.txt  "})
    assert ingest_res.status_code == 200
    assert ingest_res.json() == {"source": "notes.txt", "chunks_count": 1}

    query_res = client.post("/query", json={"query": "  What does Hybrid RAG combine?  "})
    assert query_res.status_code == 200
    assert query_res.json() == {
        "query": "What does Hybrid RAG combine?",
        "answer": "It combines BM25 and FAISS.",
        "sources": [{"content": "Hybrid RAG combines BM25 and FAISS.", "metadata": {"page": 1}}],
    }

    mock_proc.assert_called_once_with("notes.txt")
    mock_vs.assert_called_once_with(chunks)
    mock_ret.assert_called_once_with("What does Hybrid RAG combine?", chunks, faiss_store=fake_store)
    mock_agent.assert_called_once_with("What does Hybrid RAG combine?", chunks)


def test_upload_sanitizes_source_metadata_and_cleans_temp_file(monkeypatch):
    fake_store = MagicMock()
    seen = {}

    def _fake_processor(path):
        seen["exists_during_process"] = path.is_file()
        seen["suffix"] = path.suffix
        seen["content"] = path.read_bytes()
        seen["path"] = path
        return [Document(page_content="Uploaded content", metadata={"source": str(path)})]

    monkeypatch.setattr(main, "smart_processor", _fake_processor)
    monkeypatch.setattr(main, "vector_store", MagicMock(return_value=fake_store))

    res = client.post(
        "/upload",
        files={"file": ("../../secret/notes.txt", b"hello rag", "text/plain")},
    )
    assert res.status_code == 200
    assert res.json() == {"source": "notes.txt", "chunks_count": 1}
    assert seen["exists_during_process"] is True
    assert seen["suffix"] == ".txt"
    assert seen["content"] == b"hello rag"
    assert not seen["path"].exists()
    assert main.app.state.rag_index.chunks[0].metadata["source"] == "notes.txt"
    assert main.app.state.rag_index.faiss_store is fake_store


@pytest.mark.parametrize(
    "filename,body,expected_detail",
    [
        ("data.csv", b"a,b", "Unsupported file type"),
        ("empty.pdf", b"", "Uploaded file is empty"),
    ],
)
def test_upload_rejects_invalid_file(filename, body, expected_detail):
    res = client.post("/upload", files={"file": (filename, body, "application/octet-stream")})
    assert res.status_code == 400
    assert expected_detail in res.json()["detail"]


def test_query_requires_ingested_docs():
    res = client.post("/query", json={"query": "What is Hybrid RAG?"})
    assert res.status_code == 400
    assert "No documents ingested" in res.json()["detail"]


@pytest.mark.parametrize("bad_query", ["", "   "])
def test_query_rejects_blank_query(bad_query):
    res = client.post("/query", json={"query": bad_query})
    assert res.status_code == 422


def test_query_returns_fallback_when_no_docs_retrieved(monkeypatch):
    chunks = [Document(page_content="Irrelevant")]
    main.app.state.rag_index = main._RagIndex(
        chunks=chunks,
        faiss_store=MagicMock(),
        fingerprint="fp-1",
    )

    mock_ret = MagicMock(return_value=[])
    mock_agent = MagicMock()
    monkeypatch.setattr(main, "get_cached_answer", MagicMock(return_value=None))
    monkeypatch.setattr(main, "retriever", mock_ret)
    monkeypatch.setattr(main, "agent", mock_agent)

    res = client.post("/query", json={"query": "Unknown topic?"})
    assert res.status_code == 200
    assert res.json() == {
        "query": "Unknown topic?",
        "answer": "I didn't find enough information in the documents.",
        "sources": [],
    }
    mock_agent.assert_not_called()


def test_query_uses_and_populates_cache(monkeypatch):
    chunks = [Document(page_content="Cached doc", metadata={"source": "doc.txt"})]
    main.app.state.rag_index = main._RagIndex(
        chunks=chunks,
        faiss_store=MagicMock(),
        fingerprint="fp-cache",
    )

    mock_get = MagicMock(return_value=None)
    mock_set = MagicMock(return_value=True)
    mock_ret = MagicMock(return_value=chunks)
    mock_agent = MagicMock(return_value="Fresh answer")

    monkeypatch.setattr(main, "get_cached_answer", mock_get)
    monkeypatch.setattr(main, "set_cached_answer", mock_set)
    monkeypatch.setattr(main, "retriever", mock_ret)
    monkeypatch.setattr(main, "agent", mock_agent)

    res1 = client.post("/query", json={"query": "What is cached?"})
    assert res1.status_code == 200
    assert res1.json()["answer"] == "Fresh answer"
    mock_get.assert_called_once_with("What is cached?", "fp-cache")
    mock_set.assert_called_once_with(
        "What is cached?",
        "fp-cache",
        answer="Fresh answer",
        sources=[{"content": "Cached doc", "metadata": {"source": "doc.txt"}}],
    )

    mock_ret.reset_mock()
    mock_agent.reset_mock()
    mock_get.return_value = {
        "answer": "Fresh answer",
        "sources": [{"content": "Cached doc", "metadata": {"source": "doc.txt"}}],
    }

    res2 = client.post("/query", json={"query": "What is cached?"})
    assert res2.status_code == 200
    assert res2.json()["answer"] == "Fresh answer"
    mock_ret.assert_not_called()
    mock_agent.assert_not_called()


def test_error_mapping(monkeypatch):
    monkeypatch.setattr(main, "smart_processor", MagicMock(side_effect=FileNotFoundError("missing.pdf")))
    assert client.post("/ingest", json={"source": "missing.pdf"}).status_code == 404

    monkeypatch.setattr(main, "smart_processor", MagicMock(side_effect=ValueError("Unsupported file type")))
    assert client.post("/ingest", json={"source": "bad.csv"}).status_code == 400

    safe_client = TestClient(main.app, raise_server_exceptions=False)
    monkeypatch.setattr(main, "smart_processor", MagicMock(side_effect=RuntimeError("secret stack")))
    res = safe_client.post("/ingest", json={"source": "doc.pdf"})
    assert res.status_code == 500
    assert res.json() == {"detail": "Internal server error"}

    monkeypatch.setattr(
        main,
        "smart_processor",
        MagicMock(side_effect=main.EmbeddingRateLimitError("Embedding quota exceeded", retry_after=40)),
    )
    rate_res = safe_client.post("/ingest", json={"source": "doc.pdf"})
    assert rate_res.status_code == 429
    assert rate_res.headers["Retry-After"] == "40"
    assert "Embedding quota exceeded" in rate_res.json()["detail"]

    class GoogleGenerativeAIError(Exception):
        pass

    monkeypatch.setattr(
        main,
        "smart_processor",
        MagicMock(side_effect=GoogleGenerativeAIError("bad key")),
    )
    upstream_res = safe_client.post("/ingest", json={"source": "doc.pdf"})
    assert upstream_res.status_code == 502
    assert "Upstream service error" in upstream_res.json()["detail"]

    monkeypatch.setattr(
        main,
        "smart_processor",
        MagicMock(
            side_effect=Exception(
                "[400] Bad Request\nFunction id '74e6ba8f-affb-4847-80e5-1d0a79d3b834': DEGRADED function cannot be invoked"
            )
        ),
    )
    degraded_res = safe_client.post("/ingest", json={"source": "doc.pdf"})
    assert degraded_res.status_code == 502
    assert "Upstream service error" in degraded_res.json()["detail"]

    monkeypatch.setattr(
        main,
        "smart_processor",
        MagicMock(side_effect=requests.exceptions.ReadTimeout("Read timed out")),
    )
    timeout_res = safe_client.post("/ingest", json={"source": "doc.pdf"})
    assert timeout_res.status_code == 502
    assert "Upstream service error" in timeout_res.json()["detail"]


def test_rate_limit_allows_30_requests_per_minute_then_resets(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: now[0])

    for _ in range(30):
        assert client.get("/health").status_code == 200

    blocked = client.get("/health")
    assert blocked.status_code == 429
    assert "30 requests per minute" in blocked.json()["detail"]
    assert int(blocked.headers["Retry-After"]) >= 1

    now[0] += 60.1
    assert client.get("/health").status_code == 200

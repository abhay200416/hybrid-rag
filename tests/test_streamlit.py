from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import src.streamlit as st_app


def _fake_response(status_code: int, json_body: dict, headers: dict | None = None):
    req = httpx.Request("GET", "http://127.0.0.1:8000/test")
    return httpx.Response(status_code, json=json_body, headers=headers, request=req)


def test_api_helpers_call_expected_endpoints(monkeypatch):
    calls = []

    def _mock_request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if url.endswith("/health"):
            return _fake_response(200, {"status": "ok", "name": "hybrid_rag", "version": "0.01"})
        if url.endswith("/upload"):
            return _fake_response(200, {"source": "notes.txt", "chunks_count": 3})
        if url.endswith("/ingest"):
            return _fake_response(200, {"source": "doc.pdf", "chunks_count": 5})
        return _fake_response(
            200,
            {
                "query": "What is RAG?",
                "answer": "Hybrid RAG",
                "sources": [{"content": "snippet", "metadata": {"source": "notes.txt"}}],
            },
        )

    monkeypatch.setattr(st_app.httpx, "request", _mock_request)

    assert st_app.check_health("http://127.0.0.1:8000/")["status"] == "ok"
    assert st_app.upload_document("http://127.0.0.1:8000", "notes.txt", b"hi", "text/plain") == {
        "source": "notes.txt",
        "chunks_count": 3,
    }
    assert st_app.ingest_source("http://127.0.0.1:8000", "doc.pdf") == {
        "source": "doc.pdf",
        "chunks_count": 5,
    }
    assert st_app.query_rag("http://127.0.0.1:8000", "What is RAG?")["answer"] == "Hybrid RAG"

    assert [c[0] for c in calls] == ["GET", "POST", "POST", "POST"]
    assert [c[1] for c in calls] == [
        "http://127.0.0.1:8000/health",
        "http://127.0.0.1:8000/upload",
        "http://127.0.0.1:8000/ingest",
        "http://127.0.0.1:8000/query",
    ]


def test_api_helpers_surface_rate_limit_and_connection_errors(monkeypatch):
    monkeypatch.setattr(
        st_app.httpx,
        "request",
        MagicMock(
            return_value=_fake_response(
                429,
                {"detail": "Rate limit exceeded."},
                headers={"Retry-After": "12"},
            )
        ),
    )
    with pytest.raises(RuntimeError, match="Rate limit exceeded.*Retry after 12s"):
        st_app.query_rag("http://127.0.0.1:8000", "hi")

    monkeypatch.setattr(
        st_app.httpx,
        "request",
        MagicMock(side_effect=httpx.ConnectError("connection refused")),
    )
    with pytest.raises(RuntimeError, match="Could not reach API"):
        st_app.check_health("http://127.0.0.1:8000")

    monkeypatch.setattr(
        st_app.httpx,
        "request",
        MagicMock(side_effect=httpx.ReadTimeout("timed out")),
    )
    with pytest.raises(RuntimeError, match="timed out after 3600s"):
        st_app.upload_document("http://127.0.0.1:8000", "doc.pdf", b"%PDF-1.4")


def test_streamlit_app_renders_and_queries(monkeypatch):
    def _mock_request(method, url, **kwargs):
        if url.endswith("/health"):
            return _fake_response(200, {"status": "ok", "name": "hybrid_rag", "version": "0.01"})
        if url.endswith("/ingest"):
            return _fake_response(200, {"source": "notes.txt", "chunks_count": 2})
        return _fake_response(
            200,
            {
                "query": "Summarize",
                "answer": "Grounded summary",
                "sources": [{"content": "Chunk text", "metadata": {"source": "notes.txt", "page": 1}}],
            },
        )

    monkeypatch.setattr(httpx, "request", _mock_request)

    app_path = Path(__file__).resolve().parent.parent / "src" / "streamlit.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception
    assert any("Connected" in s.value for s in at.sidebar.success)

    at.sidebar.text_input[1].input("notes.txt").run()
    at.sidebar.button[2].click().run()
    assert not at.exception
    assert at.session_state["active_doc"] == {"source": "notes.txt", "chunks_count": 2}

    at.chat_input[0].set_value("Summarize").run()
    assert not at.exception
    assert at.session_state["messages"][-1]["content"] == "Grounded summary"

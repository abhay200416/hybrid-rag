import os
from pathlib import Path
import sys
from typing import Any

import httpx

_SRC_DIR = str(Path(__file__).resolve().parent)
_removed_src_dir = _SRC_DIR in sys.path
if _removed_src_dir:
    sys.path = [p for p in sys.path if p != _SRC_DIR]
import streamlit as st  # noqa: E402

if _removed_src_dir:
    sys.path.insert(0, _SRC_DIR)

DEFAULT_API_URL = os.getenv("HYBRID_RAG_API_URL", "http://127.0.0.1:8000")


def _extract_error(response: httpx.Response) -> str:
    """Return a user-friendly error message from a FastAPI error response."""
    detail: str
    try:
        payload = response.json()
        detail = str(payload.get("detail") or response.text or f"HTTP {response.status_code}")
    except ValueError:
        detail = response.text or f"HTTP {response.status_code}"

    if response.status_code == 429 and "Retry-After" in response.headers:
        return f"{detail} (Retry after {response.headers['Retry-After']}s)"
    return detail


def _request(
    method: str,
    base_url: str,
    path: str,
    *,
    timeout: float = 120.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Send an HTTP request to the FastAPI backend and return parsed JSON."""
    url = f"{base_url.rstrip('/')}{path}"
    try:
        response = httpx.request(method, url, timeout=timeout, **kwargs)
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"Request to {url} timed out after {timeout:.0f}s.") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Could not reach API at {url}: {exc}") from exc

    if response.is_error:
        raise RuntimeError(_extract_error(response))
    return response.json()


def check_health(base_url: str) -> dict[str, Any]:
    """Check FastAPI service health via GET /health."""
    return _request("GET", base_url, "/health", timeout=5.0)


UPLOAD_TIMEOUT_SECONDS = 3600.0
QUERY_TIMEOUT_SECONDS = 300.0


def upload_document(
    base_url: str,
    filename: str,
    content: bytes,
    content_type: str | None = None,
) -> dict[str, Any]:
    """Upload a PDF or text file via POST /upload."""
    mime = content_type or "application/octet-stream"
    return _request(
        "POST",
        base_url,
        "/upload",
        timeout=UPLOAD_TIMEOUT_SECONDS,
        files={"file": (filename, content, mime)},
    )


def ingest_source(base_url: str, source: str) -> dict[str, Any]:
    """Ingest a local file path or PDF URL via POST /ingest."""
    return _request("POST", base_url, "/ingest", timeout=UPLOAD_TIMEOUT_SECONDS, json={"source": source})


def query_rag(base_url: str, query: str) -> dict[str, Any]:
    """Send a question to POST /query and return answer + retrieved sources."""
    return _request("POST", base_url, "/query", timeout=QUERY_TIMEOUT_SECONDS, json={"query": query})


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            meta = src.get("metadata") or {}
            label = meta.get("source") or "Document"
            page = meta.get("page")
            header = f"**{idx}. {label}**" + (f" · page {page}" if page is not None else "")
            st.markdown(header)
            st.caption(src.get("content", ""))


def _render_sidebar() -> str:
    with st.sidebar:
        st.header("Hybrid RAG")
        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL).strip() or DEFAULT_API_URL

        refresh_health = st.button("Refresh API Status", use_container_width=True)
        if (
            refresh_health
            or st.session_state.get("health_url") != api_url
            or "health_status" not in st.session_state
        ):
            try:
                st.session_state.health_status = (True, check_health(api_url))
            except RuntimeError as exc:
                st.session_state.health_status = (False, str(exc))
            st.session_state.health_url = api_url

        is_healthy, health_payload = st.session_state.health_status
        if is_healthy:
            st.success(
                f"Connected · {health_payload.get('name', 'api')} v{health_payload.get('version', '')}"
            )
        else:
            st.error(f"API offline: {health_payload}")

        active_doc = st.session_state.get("active_doc")
        if active_doc:
            st.info(
                f"Indexed: **{active_doc['source']}** ({active_doc['chunks_count']} chunks)"
            )
        else:
            st.caption("No document indexed in this session yet.")

        st.divider()
        st.subheader("Add Knowledge")
        upload_tab, path_tab = st.tabs(["Upload File", "Path / URL"])

        with upload_tab:
            uploaded = st.file_uploader("Choose a .pdf or .txt file", type=["pdf", "txt"])
            if st.button("Index File", type="primary", use_container_width=True, disabled=uploaded is None):
                with st.spinner("Uploading and indexing document..."):
                    try:
                        res = upload_document(
                            api_url,
                            uploaded.name,
                            uploaded.getvalue(),
                            uploaded.type,
                        )
                        st.session_state.active_doc = res
                        st.success(f"Indexed {res['source']} ({res['chunks_count']} chunks)")
                    except RuntimeError as exc:
                        st.error(str(exc))

        with path_tab:
            source_input = st.text_input(
                "Local path or PDF URL",
                placeholder="https://example.com/doc.pdf or C:/docs/notes.txt",
            )
            if st.button("Ingest Source", use_container_width=True, disabled=not source_input.strip()):
                with st.spinner("Ingesting and indexing source..."):
                    try:
                        res = ingest_source(api_url, source_input.strip())
                        st.session_state.active_doc = res
                        st.success(f"Indexed {res['source']} ({res['chunks_count']} chunks)")
                    except RuntimeError as exc:
                        st.error(str(exc))

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return api_url


def main() -> None:
    """Render the Streamlit Hybrid RAG frontend connected to FastAPI endpoints."""
    st.set_page_config(page_title="Hybrid RAG", page_icon="🔎", layout="wide")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("active_doc", None)

    api_url = _render_sidebar()

    st.title("Hybrid RAG Assistant")
    st.caption("BM25 + FAISS retrieval · Cross-Encoder reranking · Guarded Gemini/Groq answers")

    if not st.session_state.messages and not st.session_state.active_doc:
        st.info("Upload a `.pdf` or `.txt` file (or ingest a URL/path) in the sidebar to begin.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("sources", []))

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    data = query_rag(api_url, prompt)
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    st.markdown(answer)
                    _render_sources(sources)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except RuntimeError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()

from unittest.mock import MagicMock

from langchain_core.documents import Document
import pytest
import requests

from src.ingestion import embedding


@pytest.fixture(autouse=True)
def _reset_nvidia_cooldown():
    embedding._nvidia_unhealthy_until = 0.0
    yield
    embedding._nvidia_unhealthy_until = 0.0


def test_vector_store_rejects_empty_chunks():
    with pytest.raises(ValueError, match="chunks must not be empty"):
        embedding.vector_store([])


def test_get_embeddings_uses_nvidia_and_validates_config(monkeypatch):
    nvidia_client = MagicMock()
    mock_nv = MagicMock(return_value=nvidia_client)
    monkeypatch.setattr(embedding, "NVIDIAEmbeddings", mock_nv)

    monkeypatch.setattr(embedding.settings, "nvidia_embedding_model", "nvidia/nv-embed")
    monkeypatch.setattr(embedding.settings, "nvidia_api_key", "nv-secret")
    assert embedding.get_embeddings() is nvidia_client
    mock_nv.assert_called_once_with(api_key="nv-secret", model="nvidia/nv-embed")

    monkeypatch.setattr(embedding.settings, "nvidia_api_key", "   ")
    with pytest.raises(ValueError, match="nvidia_api_key is required"):
        embedding.get_embeddings()

    monkeypatch.setattr(embedding.settings, "nvidia_embedding_model", "")
    with pytest.raises(ValueError, match="nvidia_embedding_model must be configured"):
        embedding.get_embeddings()


def test_vector_store_embeds_and_stores_chunks(monkeypatch):
    chunks = [Document(page_content="hello world", metadata={"source": "doc.txt"})]
    fake_embeddings = MagicMock()
    fake_store = MagicMock()

    mock_get_emb = MagicMock(return_value=fake_embeddings)
    mock_from_docs = MagicMock(return_value=fake_store)
    monkeypatch.setattr(embedding, "get_embeddings", mock_get_emb)
    monkeypatch.setattr(embedding.FAISS, "from_documents", mock_from_docs)

    result = embedding.vector_store(chunks)

    assert result is fake_store
    mock_get_emb.assert_called_once_with()
    mock_from_docs.assert_called_once_with(chunks, fake_embeddings)


def test_vector_store_reraises_errors(monkeypatch):
    chunks = [Document(page_content="hello world")]
    monkeypatch.setattr(embedding, "get_embeddings", MagicMock())
    monkeypatch.setattr(
        embedding.FAISS,
        "from_documents",
        MagicMock(side_effect=RuntimeError("faiss error")),
    )

    with pytest.raises(RuntimeError, match="faiss error"):
        embedding.vector_store(chunks)


def test_vector_store_batches_and_retries_on_429(monkeypatch):
    chunks = [Document(page_content=f"chunk {i}") for i in range(105)]
    fake_store = MagicMock()
    sleeps = []

    monkeypatch.setattr(embedding, "get_embeddings", MagicMock())
    monkeypatch.setattr(embedding.time, "sleep", sleeps.append)

    mock_from_docs = MagicMock(
        side_effect=[
            RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 12.5s."),
            fake_store,
        ]
    )
    monkeypatch.setattr(embedding.FAISS, "from_documents", mock_from_docs)

    result = embedding.vector_store(chunks)

    assert result is fake_store
    assert sleeps == [13]
    assert mock_from_docs.call_count == 2
    assert len(mock_from_docs.call_args_list[0].args[0]) == 100
    fake_store.add_documents.assert_called_once_with(chunks[100:])


def test_vector_store_raises_rate_limit_error_after_retries_exhausted(monkeypatch):
    chunks = [Document(page_content="hello")]
    sleeps = []

    monkeypatch.setattr(embedding, "get_embeddings", MagicMock())
    monkeypatch.setattr(embedding.time, "sleep", sleeps.append)
    monkeypatch.setattr(
        embedding.FAISS,
        "from_documents",
        MagicMock(side_effect=RuntimeError("429 RESOURCE_EXHAUSTED 'retryDelay': '7s'")),
    )

    with pytest.raises(embedding.EmbeddingRateLimitError) as exc_info:
        embedding.vector_store(chunks)

    assert exc_info.value.retry_after == 8
    assert sleeps == [8, 8]


def test_vector_store_falls_back_when_nvidia_degraded_or_timed_out(monkeypatch):
    chunks = [Document(page_content="hello world")]
    fake_nvidia = MagicMock()
    fake_google = MagicMock()
    fake_hf = MagicMock()
    fake_store = MagicMock()

    monkeypatch.setattr(embedding, "get_embeddings", MagicMock(return_value=fake_nvidia))
    monkeypatch.setattr(embedding.settings, "google_api_key", "g-secret")
    monkeypatch.setattr(embedding, "GoogleGenerativeAIEmbeddings", MagicMock(return_value=fake_google))
    monkeypatch.setattr(embedding, "HuggingFaceEmbeddings", MagicMock(return_value=fake_hf))

    mock_from_docs = MagicMock(
        side_effect=[
            Exception("[400] Bad Request\nFunction id 'abc': DEGRADED function cannot be invoked"),
            RuntimeError("429 RESOURCE_EXHAUSTED 'quotavalue': '0'"),
            fake_store,
        ]
    )
    monkeypatch.setattr(embedding.FAISS, "from_documents", mock_from_docs)

    result = embedding.vector_store(chunks)

    assert result is fake_store
    assert [call.args[1] for call in mock_from_docs.call_args_list] == [
        fake_nvidia,
        fake_google,
        fake_hf,
    ]


def test_vector_store_falls_back_to_google_on_read_timeout(monkeypatch):
    chunks = [Document(page_content="hello world")]
    fake_nvidia = MagicMock()
    fake_google = MagicMock()
    fake_store = MagicMock()

    mock_hf = MagicMock()
    monkeypatch.setattr(embedding, "get_embeddings", MagicMock(return_value=fake_nvidia))
    monkeypatch.setattr(embedding.settings, "google_api_key", "g-secret")
    monkeypatch.setattr(embedding, "GoogleGenerativeAIEmbeddings", MagicMock(return_value=fake_google))
    monkeypatch.setattr(embedding, "HuggingFaceEmbeddings", mock_hf)

    mock_from_docs = MagicMock(
        side_effect=[
            requests.exceptions.ReadTimeout("HTTPSConnectionPool(host='integrate.api.nvidia.com', port=443): Read timed out."),
            fake_store,
        ]
    )
    monkeypatch.setattr(embedding.FAISS, "from_documents", mock_from_docs)

    result = embedding.vector_store(chunks)

    assert result is fake_store
    assert mock_from_docs.call_args_list[1].args[1] is fake_google
    mock_hf.assert_not_called()

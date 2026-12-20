from unittest.mock import MagicMock

from langchain_community.cross_encoders import BaseCrossEncoder
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
import pytest

from src.config import settings
from src.ingestion import retrieve


@pytest.fixture(autouse=True)
def _clear_reranker_cache():
    retrieve._get_reranker_model.cache_clear()
    yield
    retrieve._get_reranker_model.cache_clear()


class _FakeRetriever(BaseRetriever):
    docs: list[Document]
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.docs[: self.k]


class _FakeCrossEncoder(BaseCrossEncoder):
    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        # Score docs higher when they contain "hybrid".
        return [1.0 if "hybrid" in doc_text else 0.1 for _, doc_text in text_pairs]


@pytest.mark.parametrize("bad_query", ["", "   ", None])
def test_retriever_rejects_empty_query(bad_query):
    docs = [Document(page_content="hello")]
    with pytest.raises(ValueError, match="Query must not be empty"):
        retrieve.retriever(bad_query, docs)


def test_retriever_rejects_empty_chunks():
    with pytest.raises(ValueError, match="chunks must not be empty"):
        retrieve.retriever("what is rag?", [])


def test_retriever_runs_hybrid_ensemble_and_reranker(monkeypatch):
    chunks = [
        Document(page_content="unrelated text"),
        Document(page_content="hybrid rag architecture"),
    ]
    fake_bm25 = _FakeRetriever(docs=chunks)
    fake_faiss_ret = _FakeRetriever(docs=list(reversed(chunks)))

    fake_store = MagicMock()
    fake_store.as_retriever.return_value = fake_faiss_ret

    mock_bm25_from_docs = MagicMock(return_value=fake_bm25)
    mock_cross_encoder = MagicMock(return_value=_FakeCrossEncoder())
    monkeypatch.setattr(retrieve.BM25Retriever, "from_documents", mock_bm25_from_docs)
    monkeypatch.setattr(retrieve, "HuggingFaceCrossEncoder", mock_cross_encoder)

    results = retrieve.retriever("hybrid", chunks, faiss_store=fake_store)

    assert len(results) == 2
    assert results[0].page_content == "hybrid rag architecture"
    fake_store.as_retriever.assert_called_once_with(
        search_kwargs={"k": settings.sementic_search_k}
    )
    mock_bm25_from_docs.assert_called_once_with(chunks)
    assert fake_bm25.k == settings.keyword_matching_k
    mock_cross_encoder.assert_called_once_with(model_name=settings.reranker_model)


def test_retriever_builds_vector_store_when_omitted_and_reraises(monkeypatch):
    chunks = [Document(page_content="test")]
    mock_vs = MagicMock(side_effect=RuntimeError("embed failed"))
    monkeypatch.setattr(retrieve, "vector_store", mock_vs)

    with pytest.raises(RuntimeError, match="embed failed"):
        retrieve.retriever("query", chunks)

    mock_vs.assert_called_once_with(chunks)


def test_retriever_caches_cross_encoder_across_queries(monkeypatch):
    chunks = [Document(page_content="hybrid rag architecture")]
    fake_bm25 = _FakeRetriever(docs=chunks)
    fake_faiss_ret = _FakeRetriever(docs=chunks)
    fake_store = MagicMock()
    fake_store.as_retriever.return_value = fake_faiss_ret

    mock_cross_encoder = MagicMock(return_value=_FakeCrossEncoder())
    monkeypatch.setattr(retrieve.BM25Retriever, "from_documents", MagicMock(return_value=fake_bm25))
    monkeypatch.setattr(retrieve, "HuggingFaceCrossEncoder", mock_cross_encoder)

    retrieve.retriever("first query", chunks, faiss_store=fake_store)
    retrieve.retriever("second query", chunks, faiss_store=fake_store)

    mock_cross_encoder.assert_called_once_with(model_name=settings.reranker_model)

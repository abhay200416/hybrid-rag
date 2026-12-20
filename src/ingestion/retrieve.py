from functools import lru_cache

from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import settings
from src.ingestion.embedding import vector_store
from src.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_reranker_model(model_name: str) -> HuggingFaceCrossEncoder:
    """Cache the cross-encoder model in memory so weights load once per process."""
    return HuggingFaceCrossEncoder(model_name=model_name)


def retriever(
    query: str,
    chunks: list[Document],
    faiss_store: FAISS | None = None,
) -> list[Document]:
    """Retrieve and rerank relevant documents using hybrid FAISS + BM25 search."""
    if not query or not query.strip():
        logger.error("Query is missing or empty")
        raise ValueError("Query must not be empty")
    if not chunks:
        logger.error("No document chunks provided to retriever")
        raise ValueError("chunks must not be empty")

    try:
        store = faiss_store if faiss_store is not None else vector_store(chunks)
        faiss_retrieval = store.as_retriever(
            search_kwargs={"k": settings.sementic_search_k}
        )
        bm25_retrieval = BM25Retriever.from_documents(chunks)
        bm25_retrieval.k = settings.keyword_matching_k

        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retrieval, faiss_retrieval],
            weights=[0.5, 0.5],
        )

        reranker_model = _get_reranker_model(settings.reranker_model)
        reranker = CrossEncoderReranker(
            model=reranker_model,
            top_n=settings.reranker_top_n,
        )
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=reranker,
            base_retriever=ensemble_retriever,
        )

        reranked_docs = compression_retriever.invoke(query)
        logger.info("Retrieved %d reranked document(s)", len(reranked_docs))
        return reranked_docs
    except Exception:
        logger.exception("Failed to retrieve documents for query: %s", query)
        raise

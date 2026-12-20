from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
import pytest

from src import generation
from src.config import settings


@pytest.mark.parametrize("bad_query", ["", "   ", None])
def test_agent_rejects_empty_query(bad_query):
    with pytest.raises(ValueError, match="Query must not be empty"):
        generation.agent(bad_query, [Document(page_content="Hybrid RAG")])


@pytest.mark.parametrize("bad_docs", [[], None])
def test_agent_rejects_empty_docs(bad_docs):
    with pytest.raises(ValueError, match="docs must not be empty"):
        generation.agent("What is Hybrid RAG?", bad_docs)


def test_agent_rejects_blank_doc_content():
    with pytest.raises(ValueError, match="docs must contain non-empty content"):
        generation.agent("What is Hybrid RAG?", [Document(page_content="   ")])


def test_agent_invokes_with_docs_pii_redaction_and_langfuse(monkeypatch):
    captured = {}

    class _CapturingFakeChatModel(GenericFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            captured["messages"] = messages
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    primary = _CapturingFakeChatModel(messages=iter([AIMessage(content="Grounded answer")]))
    fallback = GenericFakeChatModel(messages=iter([AIMessage(content="Fallback answer")]))
    fake_handler = MagicMock()

    mock_google = MagicMock(return_value=primary)
    mock_groq = MagicMock(return_value=fallback)
    mock_langfuse = MagicMock()
    mock_cb = MagicMock(return_value=fake_handler)

    monkeypatch.setattr(generation, "ChatGoogleGenerativeAI", mock_google)
    monkeypatch.setattr(generation, "ChatGroq", mock_groq)
    monkeypatch.setattr(generation, "Langfuse", mock_langfuse)
    monkeypatch.setattr(generation, "CallbackHandler", mock_cb)

    query = "What does Hybrid RAG combine?"
    docs = [
        Document(page_content="Hybrid RAG combines BM25 and FAISS."),
        Document(page_content="Contact alice@example.com for details."),
    ]
    answer = generation.agent(query, docs)

    assert answer == "Grounded answer"
    mock_google.assert_called_once_with(
        model=settings.google_model,
        google_api_key=settings.google_api_key,
        temperature=0,
    )
    mock_groq.assert_called_once_with(
        model=settings.groq_model,
        groq_api_key=settings.groq_api_key,
        temperature=0,
    )
    mock_langfuse.assert_called_once_with(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )
    mock_cb.assert_called_once_with(public_key=settings.langfuse_public_key)

    sent_prompt = captured["messages"][-1].content
    assert query in sent_prompt
    assert "Hybrid RAG combines BM25 and FAISS." in sent_prompt
    assert "alice@example.com" not in sent_prompt
    assert "[REDACTED_EMAIL]" in sent_prompt


def test_agent_reraises_errors(monkeypatch):
    monkeypatch.setattr(
        generation,
        "ChatGoogleGenerativeAI",
        MagicMock(side_effect=RuntimeError("model init failed")),
    )
    with pytest.raises(RuntimeError, match="model init failed"):
        generation.agent("What is Hybrid RAG?", [Document(page_content="Hybrid RAG")])


def test_agent_continues_when_langfuse_fails_and_rejects_empty_answer(monkeypatch):
    primary = GenericFakeChatModel(messages=iter([AIMessage(content="Answer without tracing")]))
    fallback = GenericFakeChatModel(messages=iter([AIMessage(content="Fallback")]))

    monkeypatch.setattr(generation, "ChatGoogleGenerativeAI", MagicMock(return_value=primary))
    monkeypatch.setattr(generation, "ChatGroq", MagicMock(return_value=fallback))
    monkeypatch.setattr(generation, "Langfuse", MagicMock(side_effect=ConnectionError("langfuse down")))

    assert generation.agent("Question?", [Document(page_content="Fact")]) == "Answer without tracing"

    empty_primary = GenericFakeChatModel(messages=iter([AIMessage(content="   ")]))
    monkeypatch.setattr(generation, "ChatGoogleGenerativeAI", MagicMock(return_value=empty_primary))
    with pytest.raises(RuntimeError, match="empty answer"):
        generation.agent("Question?", [Document(page_content="Fact")])

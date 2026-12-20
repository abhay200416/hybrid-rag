from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, PIIMiddleware
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from src.config import settings
from src.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful assistant that generates answers strictly from the provided documents. "
    "If there is not enough information in the documents, say you didn't find enough information "
    "and do not make up an answer."
)


def agent(query: str, docs: list[Document]) -> str:
    """Generate an answer from retrieved documents using a guarded LLM agent."""
    if not isinstance(query, str) or not query.strip():
        logger.error("Query is missing or empty")
        raise ValueError("Query must not be empty")
    if not docs:
        logger.error("Retrieved documents are missing or empty")
        raise ValueError("docs must not be empty")

    context = "\n\n".join(
        doc.page_content for doc in docs if doc.page_content and doc.page_content.strip()
    )
    if not context:
        logger.error("Retrieved documents contain no text content")
        raise ValueError("docs must contain non-empty content")

    try:
        model = ChatGoogleGenerativeAI(
            model=settings.google_model,
            google_api_key=settings.google_api_key,
            temperature=0,
        )
        fallback_model = ChatGroq(
            model=settings.groq_model,
            groq_api_key=settings.groq_api_key,
            temperature=0,
        )
        callbacks = []
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    base_url=settings.langfuse_base_url,
                )
                callbacks = [CallbackHandler(public_key=settings.langfuse_public_key)]
            except Exception as exc:
                logger.warning("Langfuse initialization failed; continuing without tracing: %s", exc)

        rag_agent = create_agent(
            model=model,
            system_prompt=_SYSTEM_PROMPT,
            middleware=[
                ModelFallbackMiddleware(fallback_model),
                PIIMiddleware("email", strategy="redact", apply_to_input=True),
                PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
            ],
        )

        user_prompt = f"Documents:\n{context}\n\nQuestion: {query}"
        invoke_config = {"callbacks": callbacks} if callbacks else {}
        result = rag_agent.invoke(
            {"messages": [{"role": "user", "content": user_prompt}]},
            config=invoke_config,
        )
        answer = (result["messages"][-1].text or "").strip()
        if not answer:
            raise RuntimeError("LLM returned an empty answer")
        logger.info("Generated answer successfully")
        return answer
    except Exception:
        logger.exception("Agent failed to generate answer")
        raise

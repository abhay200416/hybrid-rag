import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.metrics._answer_relevance import ResponseRelevancy
from ragas.metrics._context_precision import LLMContextPrecisionWithReference
from ragas.metrics._context_recall import LLMContextRecall
from ragas.metrics._faithfulness import Faithfulness

from src.config import settings
from src.generation import agent
from src.ingestion.embedding import get_embeddings, vector_store
from src.ingestion.retrieve import retriever
from src.ingestion.smart_processor import smart_processor
from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_PDF_FILENAME = "c9fe9c9b6840524844316f74bb1c556c.pdf"

# Randomly sampled (seed=20261220) Q&A pairs grounded in "The Constitution of India [As on 1st May, 2026]".
CONSTITUTION_EVAL_DATASET: list[dict[str, str]] = [
    {
        "user_input": (
            "Under Article 6 of the Constitution, what cut-off date for migration from "
            "Pakistan determines whether a person must be registered as a citizen of India, "
            "and what minimum residence period is required immediately before applying?"
        ),
        "reference": (
            "Under Article 6, the cut-off date is the nineteenth day of July, 1948. Persons "
            "who migrated on or after that date must be registered as citizens of India by an "
            "appointed officer on an application made before the commencement of the Constitution, "
            "and no person shall be registered unless resident in the territory of India for at "
            "least six months immediately preceding the date of the application."
        ),
    },
    {
        "user_input": (
            "Under Article 82, until when is readjustment of seat allocation in the House of "
            "the People and territorial constituencies deferred?"
        ),
        "reference": (
            "Under Article 82, readjustment is not necessary until the relevant figures for the "
            "first census taken after the year 2026 have been published (substituted for 2000 by "
            "the Constitution (Eighty-fourth Amendment) Act, 2001)."
        ),
    },
    {
        "user_input": (
            "Under Article 108, does the joint sitting procedure apply to a Money Bill, and "
            "what majority is required to pass a Bill at a joint sitting?"
        ),
        "reference": (
            "No, Article 108(1) provides that nothing in the clause applies to a Money Bill. "
            "Under Article 108(4), a Bill at a joint sitting must be passed by a majority of the "
            "total number of members of both Houses present and voting."
        ),
    },
    {
        "user_input": (
            "Under Article 113(1), can estimates for expenditure charged upon the Consolidated "
            "Fund of India be submitted to the vote of Parliament or discussed by either House?"
        ),
        "reference": (
            "Under Article 113(1), expenditure charged upon the Consolidated Fund of India shall "
            "not be submitted to the vote of Parliament, but nothing prevents the discussion in "
            "either House of Parliament of any of those estimates."
        ),
    },
    {
        "user_input": (
            "What powers does the Governor of a State have under Article 161 regarding "
            "convictions and sentences?"
        ),
        "reference": (
            "Under Article 161, the Governor of a State has the power to grant pardons, reprieves, "
            "respites, or remissions of punishment, or to suspend, remit, or commute the sentence "
            "of any person convicted of any offence against any law relating to a matter to which "
            "the executive power of the State extends."
        ),
    },
    {
        "user_input": (
            "Under Article 191, does holding office as a Union or State Minister count as holding "
            "an office of profit that disqualifies a person from State Legislature membership?"
        ),
        "reference": (
            "No. The Explanation to Article 191(1) states that a person shall not be deemed to "
            "hold an office of profit under the Government of India or any State specified in the "
            "First Schedule by reason only that he is a Minister either for the Union or for such State."
        ),
    },
    {
        "user_input": (
            "Under Article 207(1), can a financial Bill involving matters in Article 199(1)(a)-(f) "
            "be introduced in a Legislative Council, and what exception exists regarding the "
            "Governor's recommendation for amendments?"
        ),
        "reference": (
            "No, a Bill making provision for any of the matters specified in sub-clauses (a) to "
            "(f) of Article 199(1) shall not be introduced in a Legislative Council and requires "
            "the Governor's recommendation. However, no recommendation is required for moving an "
            "amendment making provision for the reduction or abolition of any tax."
        ),
    },
    {
        "user_input": (
            "Under Article 229(3), which fund bears the administrative expenses of a High Court, "
            "and what happens to fees or other moneys taken by the Court?"
        ),
        "reference": (
            "Under Article 229(3), the administrative expenses of a High Court, including all "
            "salaries, allowances, and pensions payable to or in respect of its officers and "
            "servants, are charged upon the Consolidated Fund of the State, and any fees or other "
            "moneys taken by the Court form part of that Fund."
        ),
    },
    {
        "user_input": (
            "Under Article 239AA(4), what is the maximum size of the Council of Ministers in the "
            "Legislative Assembly of the National Capital Territory of Delhi, and what happens if "
            "there is a difference of opinion between the Lieutenant Governor and his Ministers?"
        ),
        "reference": (
            "Under Article 239AA(4), the Council of Ministers consists of not more than ten per "
            "cent of the total number of members in the Legislative Assembly, with the Chief "
            "Minister at the head. In case of a difference of opinion, the Lieutenant Governor "
            "shall refer it to the President for decision and act according to that decision, and "
            "pending the decision may take immediate action where the matter is urgent."
        ),
    },
    {
        "user_input": (
            "Under Articles 243P(c) and 243Q(1) of Part IXA, what minimum population defines a "
            "Metropolitan area, and what are the three types of Municipalities constituted in every State?"
        ),
        "reference": (
            "Under Article 243P(c), a Metropolitan area means an area having a population of ten "
            "lakhs or more specified by the Governor by public notification. Under Article 243Q(1), "
            "the three types of Municipalities are a Nagar Panchayat for a transitional area, a "
            "Municipal Council for a smaller urban area, and a Municipal Corporation for a larger urban area."
        ),
    },
    {
        "user_input": (
            "What is the composition of the National Commission for Scheduled Castes under Article "
            "338(2), and who appoints its members under Article 338(3)?"
        ),
        "reference": (
            "Under Article 338(2), subject to any law made by Parliament, the Commission consists "
            "of a Chairperson, Vice-Chairperson, and three other Members. Under Article 338(3), "
            "they are appointed by the President by warrant under his hand and seal."
        ),
    },
    {
        "user_input": (
            "Under Paragraph 6 of the Fifth Schedule, who declares areas to be Scheduled Areas, "
            "and what consultation is required before increasing the area of any Scheduled Area in a State?"
        ),
        "reference": (
            "Under Paragraph 6(1) of the Fifth Schedule, the President may by order declare areas "
            "to be Scheduled Areas. Under Paragraph 6(2)(aa), the President may increase the area "
            "of any Scheduled Area in a State by order after consultation with the Governor of that State."
        ),
    },
]


def _resolve_source(source: str | Path | None) -> str:
    """Resolve a URL or local document path for evaluation ingestion."""
    if source is not None:
        text = str(source).strip()
        if not text:
            raise ValueError("source must not be empty")
        if text.startswith(("http://", "https://")):
            return text
        path = Path(text)
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation source file not found: {path}")
        return str(path)

    # Fallback keeps local runs convenient without tying library callers to a hardcoded machine path.
    default_path = Path.home() / "Downloads" / DEFAULT_PDF_FILENAME
    if default_path.is_file():
        return str(default_path)
    raise FileNotFoundError(
        f"No evaluation source provided and default PDF not found at {default_path}"
    )


def _validate_dataset(dataset: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Validate that evaluation samples exist and contain non-empty query/reference text."""
    if not dataset:
        raise ValueError("dataset must not be empty")

    validated: list[dict[str, str]] = []
    for index, item in enumerate(dataset):
        user_input = item.get("user_input", "") if isinstance(item, dict) else ""
        reference = item.get("reference", "") if isinstance(item, dict) else ""
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError(f"dataset[{index}].user_input must not be empty")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"dataset[{index}].reference must not be empty")
        validated.append({"user_input": user_input.strip(), "reference": reference.strip()})
    return validated


def build_eval_dataset(
    source: str | Path | None = None,
    dataset: Sequence[dict[str, str]] = CONSTITUTION_EVAL_DATASET,
    chunks: list[Document] | None = None,
    faiss_store: FAISS | None = None,
) -> EvaluationDataset:
    """Run the hybrid RAG pipeline across Q&A pairs and return a Ragas EvaluationDataset."""
    items = _validate_dataset(dataset)

    if chunks is None:
        resolved_source = _resolve_source(source)
        logger.info("Ingesting evaluation document from %s", resolved_source)
        chunks = smart_processor(resolved_source)

    if not chunks:
        raise ValueError("Document ingestion produced no chunks for evaluation")

    if faiss_store is None:
        logger.info("Building FAISS index once for %d chunk(s)", len(chunks))
        faiss_store = vector_store(chunks)

    samples: list[SingleTurnSample] = []
    for index, item in enumerate(items, start=1):
        query = item["user_input"]
        logger.info("Evaluating sample %d/%d", index, len(items))
        docs = retriever(query, chunks, faiss_store=faiss_store)
        answer = agent(query, docs)
        samples.append(
            SingleTurnSample(
                user_input=query,
                retrieved_contexts=[doc.page_content for doc in docs if doc.page_content],
                response=answer,
                reference=item["reference"],
            )
        )

    logger.info("Built EvaluationDataset with %d sample(s)", len(samples))
    return EvaluationDataset(samples=samples)


def _get_judge_llm():
    """Return a valid Ragas judge LLM using Gemini when valid, falling back to Groq."""
    model_name = settings.google_model.strip()
    if settings.google_api_key.strip() and model_name and " " not in model_name:
        # Avoid .with_fallbacks(): RunnableWithFallbacks.__getattr__ breaks typing.get_type_hints in Ragas.
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key,
            temperature=0,
        )

    if settings.groq_api_key.strip() and settings.groq_model.strip():
        return ChatGroq(
            model=settings.groq_model,
            groq_api_key=settings.groq_api_key,
            temperature=0,
        )

    raise ValueError("No valid judge LLM configured in settings")


def run_evaluation(
    source: str | Path | None = None,
    dataset: Sequence[dict[str, str]] = CONSTITUTION_EVAL_DATASET,
    eval_dataset: EvaluationDataset | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate the RAG pipeline using Ragas metrics and return aggregate + per-sample scores."""
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be at least 1")

    judge_embeddings = None
    if eval_dataset is None:
        selected = _validate_dataset(dataset[:max_samples] if max_samples is not None else dataset)
        resolved_source = _resolve_source(source)
        logger.info("Ingesting evaluation document from %s", resolved_source)
        chunks = smart_processor(resolved_source)
        if not chunks:
            raise ValueError("Document ingestion produced no chunks for evaluation")
        logger.info("Building FAISS index once for %d chunk(s)", len(chunks))
        faiss_store = vector_store(chunks)
        # Reuse the healthy store embeddings so Ragas scoring doesn't re-hit a degraded primary after cooldown.
        judge_embeddings = getattr(faiss_store, "embeddings", None)
        eval_dataset = build_eval_dataset(
            source=source, dataset=selected, chunks=chunks, faiss_store=faiss_store
        )
    elif not eval_dataset.samples:
        raise ValueError("eval_dataset must contain at least one sample")

    metrics = [
        Faithfulness(),
        ResponseRelevancy(strictness=1),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]
    metric_names = [metric.name for metric in metrics]

    judge_llm = _get_judge_llm()
    if judge_embeddings is None:
        judge_embeddings = get_embeddings()

    logger.info(
        "Running Ragas evaluation on %d sample(s) with metrics=%s",
        len(eval_dataset.samples),
        metric_names,
    )
    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=RunConfig(max_workers=2, timeout=300),
        raise_exceptions=False,
    )

    df = result.to_pandas()
    scores: dict[str, float] = {}
    for name in metric_names:
        if name in df.columns:
            series = df[name].dropna()
            if not series.empty:
                scores[name] = round(float(series.mean()), 4)

    return {
        "sample_count": len(eval_dataset.samples),
        "scores": scores,
        "samples": df.to_dict(orient="records"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to evaluate the RAG system against the Constitution PDF or custom source."""
    parser = argparse.ArgumentParser(description="Evaluate the Hybrid RAG pipeline with Ragas.")
    parser.add_argument(
        "--source",
        default=None,
        help="Path or URL to the source PDF/TXT (defaults to the Constitution PDF in Downloads).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate only the first N questions from the dataset.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save full evaluation scores and per-sample results as JSON.",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(source=args.source, max_samples=args.max_samples)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        logger.info("Saved evaluation report to %s", output_path)

    print(json.dumps({"sample_count": report["sample_count"], "scores": report["scores"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

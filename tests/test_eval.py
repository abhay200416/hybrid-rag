import json
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document
import pandas as pd
import pytest
from ragas import EvaluationDataset, SingleTurnSample

from src import eval as eval_module


def test_constitution_eval_dataset_is_valid():
    assert eval_module.DEFAULT_PDF_FILENAME.endswith(".pdf")
    assert len(eval_module.CONSTITUTION_EVAL_DATASET) == 12
    for item in eval_module.CONSTITUTION_EVAL_DATASET:
        assert item["user_input"].strip()
        assert item["reference"].strip()


def test_resolve_source_handles_url_file_and_errors(monkeypatch):
    assert eval_module._resolve_source("https://example.com/doc.txt") == "https://example.com/doc.txt"

    existing_file = Path(__file__).resolve()
    assert eval_module._resolve_source(existing_file) == str(existing_file)

    with pytest.raises(ValueError, match="source must not be empty"):
        eval_module._resolve_source("   ")

    with pytest.raises(FileNotFoundError, match="Evaluation source file not found"):
        eval_module._resolve_source(Path("definitely_missing_constitution_12345.pdf"))

    monkeypatch.setattr(Path, "home", staticmethod(lambda: existing_file.parent))
    with pytest.raises(FileNotFoundError, match="default PDF not found"):
        eval_module._resolve_source(None)


def test_build_eval_dataset_indexes_once_and_collects_samples(monkeypatch):
    existing_file = Path(__file__).resolve()
    fake_chunks = [Document(page_content="Article 1: India, that is Bharat, shall be a Union of States.")]
    fake_store = object()

    mock_processor = MagicMock(return_value=fake_chunks)
    mock_vector_store = MagicMock(return_value=fake_store)
    mock_retriever = MagicMock(return_value=fake_chunks)
    mock_agent = MagicMock(side_effect=["Answer 1", "Answer 2"])

    monkeypatch.setattr(eval_module, "smart_processor", mock_processor)
    monkeypatch.setattr(eval_module, "vector_store", mock_vector_store)
    monkeypatch.setattr(eval_module, "retriever", mock_retriever)
    monkeypatch.setattr(eval_module, "agent", mock_agent)

    dataset = [
        {"user_input": "Q1", "reference": "R1"},
        {"user_input": "Q2", "reference": "R2"},
    ]
    eval_ds = eval_module.build_eval_dataset(source=existing_file, dataset=dataset)

    assert isinstance(eval_ds, EvaluationDataset)
    assert len(eval_ds.samples) == 2
    assert eval_ds.samples[0].user_input == "Q1"
    assert eval_ds.samples[0].retrieved_contexts == [fake_chunks[0].page_content]
    assert eval_ds.samples[0].response == "Answer 1"
    assert eval_ds.samples[0].reference == "R1"
    assert eval_ds.samples[1].response == "Answer 2"

    mock_processor.assert_called_once_with(str(existing_file))
    mock_vector_store.assert_called_once_with(fake_chunks)
    assert mock_retriever.call_count == 2
    assert mock_retriever.call_args_list[0].kwargs == {"faiss_store": fake_store}


@pytest.mark.parametrize(
    "bad_dataset",
    [
        [],
        [{"user_input": "", "reference": "R"}],
        [{"user_input": "Q", "reference": "  "}],
    ],
)
def test_build_eval_dataset_rejects_invalid_dataset(bad_dataset):
    with pytest.raises(ValueError):
        eval_module.build_eval_dataset(dataset=bad_dataset, chunks=[Document(page_content="x")])


def test_run_evaluation_aggregates_ragas_scores(monkeypatch):
    sample = SingleTurnSample(
        user_input="How does Article 1 describe India?",
        retrieved_contexts=["Article 1: India, that is Bharat, shall be a Union of States."],
        response="India, that is Bharat, shall be a Union of States.",
        reference="Article 1 states that 'India, that is Bharat, shall be a Union of States.'",
    )
    eval_ds = EvaluationDataset(samples=[sample])

    fake_df = pd.DataFrame(
        [
            {
                "user_input": sample.user_input,
                "faithfulness": 0.9,
                "answer_relevancy": 0.8,
                "llm_context_precision_with_reference": 1.0,
                "context_recall": float("nan"),
            },
            {
                "user_input": "Q2",
                "faithfulness": 0.7,
                "answer_relevancy": 1.0,
                "llm_context_precision_with_reference": 0.5,
                "context_recall": 0.8,
            },
        ]
    )
    fake_result = MagicMock()
    fake_result.to_pandas.return_value = fake_df

    mock_llm = MagicMock()
    mock_embeddings = MagicMock()
    mock_evaluate = MagicMock(return_value=fake_result)

    monkeypatch.setattr(eval_module, "_get_judge_llm", MagicMock(return_value=mock_llm))
    monkeypatch.setattr(eval_module, "get_embeddings", MagicMock(return_value=mock_embeddings))
    monkeypatch.setattr(eval_module, "evaluate", mock_evaluate)

    report = eval_module.run_evaluation(eval_dataset=eval_ds)

    assert report["sample_count"] == 1
    assert report["scores"] == {
        "faithfulness": 0.8,
        "answer_relevancy": 0.9,
        "llm_context_precision_with_reference": 0.75,
        "context_recall": 0.8,
    }
    assert len(report["samples"]) == 2
    eval_kwargs = mock_evaluate.call_args.kwargs
    assert eval_kwargs["dataset"] is eval_ds
    assert eval_kwargs["llm"] is mock_llm
    assert eval_kwargs["embeddings"] is mock_embeddings
    assert len(eval_kwargs["metrics"]) == 4


def test_run_evaluation_validates_max_samples_and_empty_eval_dataset():
    with pytest.raises(ValueError, match="max_samples must be at least 1"):
        eval_module.run_evaluation(max_samples=0)

    with pytest.raises(ValueError, match="eval_dataset must contain at least one sample"):
        eval_module.run_evaluation(eval_dataset=EvaluationDataset(samples=[]))


def test_main_writes_output_json(monkeypatch, capsys):
    report = {
        "sample_count": 2,
        "scores": {"faithfulness": 0.95},
        "samples": [{"faithfulness": 0.95}],
    }
    mock_run = MagicMock(return_value=report)
    written = {}

    def fake_mkdir(self, parents=False, exist_ok=False):
        written["mkdir"] = (self, parents, exist_ok)

    def fake_write_text(self, data, encoding=None):
        written["path"] = self
        written["data"] = data
        written["encoding"] = encoding

    monkeypatch.setattr(eval_module, "run_evaluation", mock_run)
    monkeypatch.setattr(Path, "mkdir", fake_mkdir)
    monkeypatch.setattr(Path, "write_text", fake_write_text)

    exit_code = eval_module.main(["--source", "doc.pdf", "--max-samples", "2", "--output", "reports/eval.json"])

    assert exit_code == 0
    mock_run.assert_called_once_with(source="doc.pdf", max_samples=2)
    assert written["mkdir"] == (Path("reports"), True, True)
    assert written["path"] == Path("reports/eval.json")
    assert json.loads(written["data"]) == report
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"sample_count": 2, "scores": {"faithfulness": 0.95}}

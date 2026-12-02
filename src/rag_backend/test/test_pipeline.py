from unittest.mock import patch,Mock
from main import rag as lexical_rag

import pytest

import pipeline
from pipeline import RAGPipeline

DOCUMENTS = [
    {
        "id": "D1",
        "source": "leave_policy.txt",
        "text": "Employees receive 25 paid leaves annually."
    }
]


@patch("main.generate_answer")
def test_successful_pipeline(mock_generate):
    mock_generate.return_value = "25 paid leaves."

    answer = lexical_rag("paid leaves", DOCUMENTS)

    assert answer == "25 paid leaves."
    mock_generate.assert_called_once()

    prompt = mock_generate.call_args.args[0]
    assert "leave_policy.txt" in prompt
    assert "25 paid leaves" in prompt


@patch("main.generate_answer")
def test_no_evidence_skips_llm(mock_generate):
    answer = lexical_rag("maternity policy", DOCUMENTS)

    assert answer == "No relevant information found."
    mock_generate.assert_not_called()


@pytest.fixture
def rag(monkeypatch):
    chunks = [
    {
        "id": "c1",
        "document_id": "leave_policy.txt",
        "source": "leave_policy.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 5,
        "text": "Employees receive 25 paid leaves."
    }
    ]

    mock_store = Mock()

    mock_store.search.return_value = [
        {
            **chunks[0],
            "score": 0.85
        }
    ]

    mock_store_class = Mock(return_value=mock_store)

    mock_generator = Mock(
        return_value="Employees receive 25 paid leaves."
    )

    monkeypatch.setattr(
        pipeline,
        "InMemoryVectorStore",
        mock_store_class
    )

    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        mock_generator
    )

    return RAGPipeline(chunks)


def test_retrieve(rag):
    results = rag.retrieve("Vacation", top_k=1)

    assert len(results) == 1
    assert results[0]["id"] == "c1"

    rag.vector_store.search.assert_called_once_with(
        "Vacation", top_k=1, min_score=None
    )


def test_ask(rag):
    response = rag.ask("Vacation")

    assert response["answer"] == (
        "Employees receive 25 paid leaves."
    )

    assert len(response["sources"]) == 1


def test_generation_receives_context(rag):
    rag.ask("Vacation")

    pipeline.generate_answer.assert_called_once()

    args = pipeline.generate_answer.call_args.args

    assert len(args) == 1

    prompt = args[0]

    assert "Vacation" in prompt
    assert "leave_policy.txt" in prompt
    assert "Employees receive 25 paid leaves." in prompt


def test_no_documents(rag):
    rag.vector_store.search.return_value = []

    response = rag.ask("Vacation")

    assert response["sources"] == []
    assert response["answer"] == "No relevant documents found."

    pipeline.generate_answer.assert_not_called()


def test_vector_store_reused(rag):
    rag.ask("Vacation")
    rag.ask("Annual leave")

    pipeline.InMemoryVectorStore.assert_called_once()

    assert rag.vector_store.search.call_count == 2


def test_retrieval_error(rag):
    rag.vector_store.search.side_effect = ValueError(
        "Query cannot be empty"
    )

    with pytest.raises(ValueError):
        rag.ask("")

    pipeline.generate_answer.assert_not_called()
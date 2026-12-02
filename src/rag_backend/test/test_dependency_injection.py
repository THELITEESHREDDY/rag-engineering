from unittest.mock import Mock, patch

import pytest

from pipeline import RAGPipeline


@pytest.fixture
def store():
    return Mock(spec=["search"])


def test_injected_store(store):
    pipeline = RAGPipeline(store=store)

    assert pipeline.vector_store is store


def test_retrieval_delegation(store):
    store.search.return_value = [
        {"id": "c1", "text": "Paid leaves"}
    ]

    pipeline = RAGPipeline(store=store)

    results = pipeline.retrieve(
        "vacation",
        top_k=5,
        min_score=0.6
    )

    store.search.assert_called_once_with(
        "vacation",
        top_k=5,
        min_score=0.6
    )

    assert results == store.search.return_value


@patch("pipeline.generate_answer")
def test_no_evidence_skips_llm(mock_generate, store):
    store.search.return_value = []

    pipeline = RAGPipeline(store=store)

    response = pipeline.ask("vacation")

    assert response["answer"] == (
        "No relevant documents found."
    )

    assert response["sources"] == []

    mock_generate.assert_not_called()


def test_missing_dependency():
    with pytest.raises(ValueError):
        RAGPipeline()


def test_conflicting_dependencies(store):
    with pytest.raises(ValueError):
        RAGPipeline(chunks=[], store=store)


@patch("pipeline.generate_answer")
def test_injected_store_generation(mock_generate, store):
    store.search.return_value = [
        {
            "id": "c1",
            "document_id": "D1",
            "source": "leave.txt",
            "chunk_index": 0,
            "start_word": 0,
            "end_word": 6,
            "text": "Employees receive 25 paid leaves annually.",
            "score": 0.9
        }
    ]

    mock_generate.return_value = "25 paid leaves."

    pipeline = RAGPipeline(store=store)

    response = pipeline.ask(
        "vacation",
        min_score=0.5
    )

    assert response["answer"] == "25 paid leaves."

    store.search.assert_called_once_with(
        "vacation",
        top_k=3,
        min_score=0.5
    )

    mock_generate.assert_called_once()
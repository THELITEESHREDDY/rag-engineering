import numpy as np
import pytest

import vectore_store
from vectore_store import InMemoryVectorStore


@pytest.fixture
def store(monkeypatch):
    chunks = [
        {"id": "c1", "text": "Paid leave"},
        {"id": "c2", "text": "Health insurance"},
        {"id": "c3", "text": "Identity cards"}
    ]

    monkeypatch.setattr(
        vectore_store,
        "embed_texts",
        lambda texts: np.array([
            [1.0, 0.0],
            [0.6, 0.8],
            [0.0, 1.0]
        ])
    )

    monkeypatch.setattr(
        vectore_store,
        "embed_text",
        lambda text: np.array([1.0, 0.0])
    )

    return InMemoryVectorStore(chunks)


def test_index_size(store):
    assert len(store) == 3


def test_search_ranking(store):
    results = store.search("Vacation", top_k=3)

    assert [r["id"] for r in results] == [
        "c1", "c2", "c3"
    ]


def test_top_k(store):
    assert len(store.search("Vacation", top_k=1)) == 1


def test_top_k_exceeds_index(store):
    assert len(store.search("Vacation", top_k=10)) == 3


def test_similarity_score(store):
    results = store.search("Vacation")

    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["score"] == pytest.approx(0.6)


def test_metadata_preserved(store):
    result = store.search("Vacation")[0]

    assert result["id"] == "c1"
    assert result["text"] == "Paid leave"


def test_original_chunk_not_modified(store):
    store.search("Vacation")

    assert "score" not in store.chunks[0]


def test_empty_store():
    store = InMemoryVectorStore([])

    assert store.search("Vacation") == []


def test_empty_query(store):
    with pytest.raises(ValueError):
        store.search("   ")


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(store, top_k):
    with pytest.raises(ValueError):
        store.search("Vacation", top_k=top_k)


def test_similarity_threshold(store):
    results = store.search(
        "Vacation",
        top_k=3,
        min_score=0.7
    )

    assert len(results) == 1
    assert results[0]["id"] == "c1"


def test_threshold_removes_all_results(
    store, monkeypatch
):
    monkeypatch.setattr(
        vectore_store,
        "embed_text",
        lambda text: np.array([-1.0, 0.0])
    )

    results = store.search(
        "Unrelated question",
        min_score=0.5
    )

    assert results == []

def test_threshold_boundary(store):
    results = store.search(
        "Vacation",
        min_score=1.0
    )

    assert len(results) == 1


def test_threshold_no_matching_results(store):
    results = store.search(
        "Vacation",
        min_score=0.9,
        top_k=3
    )

    assert all(r["score"] >= 0.9 for r in results)


@pytest.mark.parametrize("threshold", [-1.1, 1.1])
def test_invalid_threshold(store, threshold):
    with pytest.raises(ValueError):
        store.search(
            "Vacation",
            min_score=threshold
        )
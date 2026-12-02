import numpy as np
import pytest

import persistent_vector_store as pvs
from persistent_vector_store import PersistentVectorStore


CHUNKS = [
    {
        "id": "c1",
        "document_id": "D1",
        "source": "leave.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 6,
        "text": "Employees receive 25 paid leaves annually."
    },
    {
        "id": "c2",
        "document_id": "D2",
        "source": "travel.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 5,
        "text": "Employees receive annual travel allowance."
    }
]


def fake_embed_text(text):
    vector = np.zeros(384, dtype=np.float32)

    if "travel" in text.lower():
        vector[1] = 1.0
    else:
        vector[0] = 1.0

    return vector


def fake_embed_texts(texts):
    return np.array([
        fake_embed_text(text)
        for text in texts
    ])


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pvs, "embed_text", fake_embed_text
    )

    monkeypatch.setattr(
        pvs, "embed_texts", fake_embed_texts
    )

    vector_store = PersistentVectorStore(
        path=str(tmp_path / "qdrant")
    )

    try:
        vector_store.add_chunks(CHUNKS)
        yield vector_store
    finally:
        vector_store.close()



def test_document_filter(store):
    results = store.search(
        "vacation",
        top_k=5,
        document_id="D2"
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "D2"


def test_unknown_document_filter(store):
    results = store.search(
        "vacation",
        document_id="unknown"
    )

    assert results == []


def test_delete_document(store):
    store.delete_document("D1")

    results = store.search("vacation", top_k=5)

    assert len(results) == 1
    assert results[0]["document_id"] == "D2"


def test_delete_unknown_document(store):
    store.delete_document("unknown")

    results = store.search("vacation", top_k=5)

    assert len(results) == 2


def test_incremental_insertion(store):
    new_chunk = {
        **CHUNKS[0],
        "id": "c3",
        "document_id": "D3",
        "source": "new.txt"
    }

    store.add_chunks([new_chunk])

    results = store.search("vacation", top_k=5)

    assert len(results) == 3


def test_replace_document(store):
    updated = {
        **CHUNKS[0],
        "id": "updated_c1",
        "text": "Employees receive 30 paid leaves."
    }

    store.replace_document("D1", [updated])

    results = store.search(
        "vacation",
        document_id="D1",
        top_k=5
    )

    assert len(results) == 1
    assert results[0]["id"] == "updated_c1"
    assert results[0]["text"] == updated["text"]


def test_replace_wrong_document(store):
    with pytest.raises(ValueError):
        store.replace_document("D1", [CHUNKS[1]])

    results = store.search(
        "vacation",
        document_id="D1"
    )

    assert len(results) == 1


def test_replace_embedding_failure(
    store, monkeypatch
):
    def failing_embedding(texts):
        raise RuntimeError("Embedding failed")

    monkeypatch.setattr(
        pvs,
        "embed_texts",
        failing_embedding
    )

    with pytest.raises(RuntimeError):
        store.replace_document(
            "D1",
            [CHUNKS[0]]
        )

    results = store.search(
        "vacation",
        document_id="D1"
    )

    assert results == []


def test_collection_initialization(store):
    assert store.client.collection_exists(
        store.collection_name
    )

def test_chunk_insertion(store):
    result = store.client.count(
        collection_name=store.collection_name,
        exact=True
    )

    assert result.count == len(CHUNKS)


def test_semantic_search(store):
    results = store.search(
        "vacation",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["id"] == "c1"
    assert results[0]["score"] > results[1]["score"]


def test_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pvs, "embed_text", fake_embed_text
    )

    monkeypatch.setattr(
        pvs, "embed_texts", fake_embed_texts
    )

    path = str(tmp_path / "persistence_db")

    first_store = PersistentVectorStore(path=path)

    try:
        first_store.add_chunks(CHUNKS)
    finally:
        first_store.close()

    second_store = PersistentVectorStore(path=path)

    try:
        results = second_store.search(
            "vacation",
            top_k=2
        )

        assert len(results) == 2
        assert results[0]["id"] == "c1"

    finally:
        second_store.close()


def test_duplicate_insertion(store):
    store.add_chunks(CHUNKS)
    store.add_chunks(CHUNKS)

    result = store.client.count(
        collection_name=store.collection_name,
        exact=True
    )

    assert result.count == len(CHUNKS)


def test_similarity_threshold(store):
    results = store.search(
        "vacation",
        top_k=2,
        min_score=0.5
    )

    assert len(results) == 1
    assert results[0]["id"] == "c1"
    assert results[0]["score"] >= 0.5


def test_empty_query(store):
    assert store.search("") == []
    assert store.search("   ") == []


def test_invalid_top_k(store):
    with pytest.raises(ValueError):
        store.search("vacation", top_k=0)

    with pytest.raises(ValueError):
        store.search("vacation", top_k=-1)
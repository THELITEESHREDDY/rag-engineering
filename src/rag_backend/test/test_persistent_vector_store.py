import numpy as np
import pytest

import persistent_vector_store as pvs


CHUNKS = [
    {
        "id": "c1",
        "document_id": "D1",
        "source": "leave.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 2,
        "text": "Paid leaves"
    },
    {
        "id": "c2",
        "document_id": "D2",
        "source": "remote.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 2,
        "text": "Remote work"
    }
]

VECTORS = np.eye(384, dtype=np.float32)[:2]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pvs,
        "embed_texts",
        lambda texts: VECTORS[:len(texts)]
    )

    monkeypatch.setattr(
        pvs,
        "embed_text",
        lambda text: VECTORS[0]
    )

    instance = pvs.PersistentVectorStore(
        path=str(tmp_path / "qdrant")
    )

    instance.add_chunks(CHUNKS)

    yield instance

    instance.close()


def test_semantic_search(store):
    results = store.search("vacation", top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "c1"
    assert results[0]["score"] == pytest.approx(1.0)


def test_metadata_preserved(store):
    result = store.search("vacation", top_k=1)[0]

    for key, value in CHUNKS[0].items():
        assert result[key] == value


def test_top_k(store):
    assert len(store.search("vacation", top_k=1)) == 1


def test_score_threshold(store):
    results = store.search(
        "vacation",
        top_k=2,
        min_score=0.5
    )

    assert len(results) == 1
    assert results[0]["id"] == "c1"


def test_repeated_ingestion(store):
    store.add_chunks(CHUNKS)

    count = store.client.count(
        collection_name=store.collection_name,
        exact=True
    ).count

    assert count == 2


def test_empty_query(store):
    assert store.search("   ") == []


def test_invalid_top_k(store):
    with pytest.raises(ValueError):
        store.search("vacation", top_k=0)


def test_empty_ingestion(store):
    store.add_chunks([])

    count = store.client.count(
        collection_name=store.collection_name,
        exact=True
    ).count

    assert count == 2
from persistent_vector_store import (
    PersistentVectorStore
)

chunks = [
    {
        "id": "c1",
        "document_id": "D1",
        "source": "leave_policy.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 6,
        "text": "Employees receive 25 paid leaves annually."
    },
    {
        "id": "c2",
        "document_id": "D2",
        "source": "remote_policy.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 5,
        "text": "Employees can work remotely twice weekly."
    }
]

store = PersistentVectorStore(
    path="./data/qdrant_search_demo"
)

try:
    store.add_chunks(chunks)
finally:
    store.close()


# Reopen without embedding the documents again
store = PersistentVectorStore(
    path="./data/qdrant_search_demo"
)

try:
    results = store.search(
        "How much annual vacation do I get?",
        top_k=2
    )

    for result in results:
        print(result["source"])
        print(result["text"])
        print("Score:", result["score"])
        print()
finally:
    store.close()
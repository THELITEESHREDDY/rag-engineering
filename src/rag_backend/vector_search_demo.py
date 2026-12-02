from vectore_store import InMemoryVectorStore

texts = [
    "Employees receive 25 paid leaves annually.",
    "The company provides health insurance.",
    "Employees must wear identity cards."
]

chunks = [
    {
        "id": f"policy.txt:{i}",
        "document_id": "policy.txt",
        "source": "policy.txt",
        "chunk_index": i,
        "start_word": 0,
        "end_word": len(text.split()),
        "text": text
    }
    for i, text in enumerate(texts)
]

store = InMemoryVectorStore(chunks)

print("Indexed chunks:", len(store))
print("Embedding shape:", store.embeddings.shape)

results = store.search(
    "How much vacation time do I get?",
    top_k=2
)

for result in results:
    print(
        result["id"],
        round(result["score"], 4),
        result["text"]
    )
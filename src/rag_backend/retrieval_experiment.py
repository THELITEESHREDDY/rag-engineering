from vectore_store import InMemoryVectorStore

texts = [
    "Employees receive 25 paid leaves annually.",
    "Employees receive health insurance.",
    "Error code AUTH_401 indicates invalid credentials.",
    "The company provides maternity leave."
]

chunks = [
    {
        "id": f"c{i}",
        "source": "policy.txt",
        "text": text
    }
    for i, text in enumerate(texts)
]

store = InMemoryVectorStore(chunks)

queries = [
    "How much vacation time do I get?",
    "Who invented the telephone?",
    "What is AUTH_401?",
    "What benefits do I receive?",
    "Do employees receive 50 paid leaves?"
]

for query in queries:
    print(f"\nQuery: {query}")

    for result in store.search(query, top_k=3):
        print(
            f"{result['score']:.4f} | "
            f"{result['text']}"
        )
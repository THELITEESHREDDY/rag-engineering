from ingestion import load_documents
from retrieval import retrieve
from generation import build_prompt, generate_answer


def rag(query: str, documents: list[dict]) -> str:

    relevant_docs = retrieve(query, documents, top_k=2)

    print("\n[DEBUG] Retrieved documents:")

    for doc in relevant_docs:
        print(doc["source"], "Score:", doc["score"])
    
    if not relevant_docs:
        return "No relevant information found."

    prompt = build_prompt(query, relevant_docs)
    print("\n[DEBUG] Augmented prompt:")
    print(prompt)
    return generate_answer(prompt)


if __name__ == "__main__":

    documents = load_documents("data")

    while True:
        query = input("\nAsk a question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        answer = rag(query, documents)

        print(f"\nAnswer: {answer}")
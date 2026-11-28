from ingestion import load_documents
from retrieval import retrieve
from generation import build_prompt, generate_answer
from chunking import chunk_documents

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

    chunks = chunk_documents(
        documents,
        chunk_size=200,
        overlap=40,
    )
    while True:
        query = input("\nAsk a question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        answer = rag(query, chunks)

        print(f"\nAnswer: {answer}")
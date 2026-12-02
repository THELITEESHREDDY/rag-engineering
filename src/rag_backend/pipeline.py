from vectore_store import InMemoryVectorStore
from generation import build_prompt, generate_answer


class RAGPipeline:

    def __init__(self, chunks: list[dict]):
        self.vector_store = InMemoryVectorStore(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3
    ) -> list[dict]:

        return self.vector_store.search(
            query,
            top_k=top_k
        )

    def ask(
        self,
        query: str,
        top_k: int = 3
    ) -> dict:

        results = self.retrieve(query, top_k)

        if not results:
            return {
                "answer": "No relevant documents found.",
                "sources": []
            }

        prompt = build_prompt(query, results)
        answer = generate_answer(prompt)

        return {
            "answer": answer,
            "sources": results
        }
from vectore_store import InMemoryVectorStore
from generation import build_prompt, generate_answer
from vector_store_protocol import VectorStore


class RAGPipeline:

    def __init__(
        self,
        chunks=None,
        *,
        store: VectorStore | None = None
    ):
        if store is not None and chunks is not None:
            raise ValueError(
                "Provide either chunks or store, not both"
            )

        if store is not None:
            self.vector_store = store

        elif chunks is not None:
            self.vector_store = InMemoryVectorStore(chunks)

        else:
            raise ValueError(
                "Either chunks or store is required"
            )

    def retrieve(
        self,
        query,
        top_k=3,
        min_score=None
    ):
        return self.vector_store.search(
            query,
            top_k=top_k,
            min_score=min_score
        )

    def ask(
        self,
        query,
        top_k=3,
        min_score=None
    ):
        results = self.retrieve(
            query,
            top_k=top_k,
            min_score=min_score
        )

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
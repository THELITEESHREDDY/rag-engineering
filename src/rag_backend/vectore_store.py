import numpy as np

from embeddings import embed_text, embed_texts


class InMemoryVectorStore:

    def __init__(self, chunks: list[dict]):
        self.chunks = [chunk.copy() for chunk in chunks]

        texts = [
            chunk["text"] for chunk in self.chunks
        ]

        self.embeddings = embed_texts(texts)

    def __len__(self):
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float | None = None
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.chunks:
            return []
        if min_score is not None:
            if not -1 <= min_score <= 1:
                raise ValueError(
                    "min_score must be between -1 and 1"
                )
        query_vector = embed_text(query)

        scores = self.embeddings @ query_vector

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            if min_score is not None and score < min_score:
                continue

            result = self.chunks[index].copy()
            result["score"] = score

            results.append(result)

        return results

        
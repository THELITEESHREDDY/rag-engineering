from typing import Protocol


class VectorStore(Protocol):

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float | None = None
    ) -> list[dict]:
        ...
from uuid import uuid5, NAMESPACE_URL
import json

from qdrant_client import QdrantClient, models

from embeddings import embed_text, embed_texts


class PersistentVectorStore:

    def __init__(
        self,
        path="./data/qdrant",
        collection_name="rag_chunks"
    ):
        self.client = QdrantClient(path=path)
        self.collection_name = collection_name

        if not self.client.collection_exists(
            self.collection_name
        ):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE
                )
            )


    @staticmethod
    def _document_filter(document_id):
        return models.Filter(
            must=[
                models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                        value=document_id
                    )
                )
            ]
        )


    @staticmethod
    def _point_id(chunk):
        key = json.dumps([
            chunk["document_id"],
            chunk["source"],
            chunk["id"]
        ])

        return str(uuid5(NAMESPACE_URL, key))

    def add_chunks(self, chunks):
        if not chunks:
            return

        texts = [
            chunk["text"] for chunk in chunks
        ]

        vectors = embed_texts(texts)

        points = [
            models.PointStruct(
                id=self._point_id(chunk),
                vector=vector.tolist(),
                payload=dict(chunk)
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True
        )

    def search(
        self,
        query,
        top_k=3,
        min_score=None,
        *,
        document_id=None
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        query_filter = (
            self._document_filter(document_id)
            if document_id is not None
            else None
        )

        query_vector = embed_text(query)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
            score_threshold=min_score,
            with_payload=True,
            with_vectors=False
        )

        return [
            {
                **point.payload,
                "score": float(point.score)
            }
            for point in response.points
        ]

    def delete_document(self, document_id):
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self._document_filter(
                    document_id
                )
            ),
            wait=True
        )

    def replace_document(self, document_id, chunks):
        if any(
            chunk["document_id"] != document_id
            for chunk in chunks
        ):
            raise ValueError(
                "All chunks must belong to the document"
            )

        self.delete_document(document_id)
        self.add_chunks(chunks)

    def close(self):
        self.client.close()
from qdrant_client import QdrantClient, models


def test_persistence(tmp_path):
    path = str(tmp_path / "qdrant")

    client = QdrantClient(path=path)

    client.create_collection(
        collection_name="test_chunks",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE
        )
    )

    client.upsert(
        collection_name="test_chunks",
        points=[
            models.PointStruct(
                id=1,
                vector=[1.0, 0.0, 0.0],
                payload={"text": "Test document"}
            )
        ]
    )

    client.close()

    reopened = QdrantClient(path=path)

    try:
        points = reopened.retrieve(
            collection_name="test_chunks",
            ids=[1]
        )

        assert len(points) == 1
        assert points[0].payload["text"] == "Test document"
    finally:
        reopened.close()
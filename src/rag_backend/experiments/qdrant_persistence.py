from qdrant_client import QdrantClient, models

DB_PATH = "./data/qdrant_demo"
COLLECTION_NAME = "rag_chunks"
VECTOR_SIZE = 384

client = QdrantClient(path=DB_PATH)

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

client.upsert(
    collection_name=COLLECTION_NAME,
    points=[
        models.PointStruct(
            id=1,
            vector=[1.0] + [0.0] * 383,
            payload={
                "document_id": "D1",
                "source": "leave_policy.txt",
                "text": "Employees receive 25 paid leaves."
            }
        )
    ]
)

client.close()

# Simulate reopening the database
client = QdrantClient(path=DB_PATH)

points = client.retrieve(
    collection_name=COLLECTION_NAME,
    ids=[1],
    with_payload=True,
    with_vectors=False
)

print("Retrieved point:", points[0].id)
print("Payload:", points[0].payload)

print(
    "Total points:",
    client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count
)

client.close()
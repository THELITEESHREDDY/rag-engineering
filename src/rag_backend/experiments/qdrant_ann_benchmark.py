import time

import numpy as np

from qdrant_client import QdrantClient, models
from experiments.ann_metrics import recall_at_k

client = QdrantClient(
    url="http://localhost:6333"
)

COLLECTION = "ann_benchmark"
DIMENSION = 384
NUM_VECTORS = 20_000
NUM_QUERIES = 50
TOP_K = 10

rng = np.random.default_rng(42)


if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)

client.create_collection(
    collection_name=COLLECTION,
    vectors_config=models.VectorParams(
        size=DIMENSION,
        distance=models.Distance.COSINE
    ),
    hnsw_config=models.HnswConfigDiff(
        m=16,
        ef_construct=100,
        full_scan_threshold=10
    ),
    optimizers_config=models.OptimizersConfigDiff(
        indexing_threshold=1000
    )
)


vectors = rng.normal(
    size=(NUM_VECTORS, DIMENSION)
).astype(np.float32)

vectors /= np.linalg.norm(
    vectors,
    axis=1,
    keepdims=True
)

client.upload_collection(
    collection_name=COLLECTION,
    vectors=vectors,
    ids=list(range(NUM_VECTORS)),
    batch_size=256,
    wait=True
)

print("Vectors inserted:", NUM_VECTORS)




deadline = time.monotonic() + 120

MIN_INDEX_COVERAGE = 0.99

while True:
    info = client.get_collection(COLLECTION)

    indexed = info.indexed_vectors_count or 0
    coverage = indexed / NUM_VECTORS

    print(
        f"Status: {info.status} | "
        f"Indexed: {indexed}/{NUM_VECTORS} | "
        f"Coverage: {coverage:.2%}"
    )

    if (
        info.status == models.CollectionStatus.GREEN
        and coverage >= MIN_INDEX_COVERAGE
    ):
        print("Index ready for benchmarking")
        break

    if time.monotonic() > deadline:
        raise RuntimeError(
            "Indexing did not complete in time"
        )

    time.sleep(2)



queries = rng.normal(
    size=(NUM_QUERIES, DIMENSION)
).astype(np.float32)

queries /= np.linalg.norm(
    queries,
    axis=1,
    keepdims=True
)


def search(query, exact=False, ef=64):
    start = time.perf_counter()

    response = client.query_points(
        collection_name=COLLECTION,
        query=query.tolist(),
        limit=TOP_K,
        search_params=models.SearchParams(
            exact=exact,
            hnsw_ef=ef
        ),
        with_payload=False,
        with_vectors=False
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    ids = [
        point.id
        for point in response.points
    ]

    return ids, elapsed_ms


# Warm up both search modes
search(queries[0], exact=True)
search(queries[0], exact=False)

ground_truth = []
exact_times = []

for query in queries:
    ids, latency = search(
        query,
        exact=True
    )

    ground_truth.append(ids)
    exact_times.append(latency)

print(
    f"Exact search: "
    f"{np.mean(exact_times):.2f} ms"
)

for ef in [16, 32, 64, 128, 256]:
    recalls = []
    latencies = []

    for query, exact_ids in zip(
        queries, ground_truth
    ):
        ann_ids, latency = search(
            query,
            exact=False,
            ef=ef
        )

        recalls.append(
            recall_at_k(
                exact_ids,
                ann_ids,
                TOP_K
            )
        )

        latencies.append(latency)

    print(
        f"ef={ef:3d} | "
        f"Recall@10={np.mean(recalls):.3f} | "
        f"Mean={np.mean(latencies):.2f} ms | "
        f"P95={np.percentile(latencies, 95):.2f} ms"
    )

client.close()
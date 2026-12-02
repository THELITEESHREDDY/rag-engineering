import time
import numpy as np

rng = np.random.default_rng(42)

DIMENSIONS = 384
TOP_K = 3

query = rng.random(DIMENSIONS, dtype=np.float32)
query /= np.linalg.norm(query)

for n in [1_000, 10_000, 100_000]:
    vectors = rng.random(
        (n, DIMENSIONS), dtype=np.float32
    )

    vectors /= np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    # Warm-up
    _ = vectors @ query

    search_times = []
    sort_times = []

    for _ in range(10):
        start = time.perf_counter()

        scores = vectors @ query

        middle = time.perf_counter()

        indices = np.argsort(
            -scores, kind="stable"
        )[:TOP_K]

        end = time.perf_counter()

        search_times.append((middle - start) * 1000)
        sort_times.append((end - middle) * 1000)

    print(
        f"Vectors: {n:>7,} | "
        f"Memory: {vectors.nbytes / 1e6:.2f} MB | "
        f"Search: {np.median(search_times):.3f} ms | "
        f"Sort: {np.median(sort_times):.3f} ms"
    )

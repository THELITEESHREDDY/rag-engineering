import numpy as np

from rag_backend.experiments.ann_metrics import recall_at_k

# Simplified 2D vectors
vectors = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [5, 5],
    [5, 6],
    [6, 5],
    [9, 9],
    [9, 10],
    [10, 9],
], dtype=np.float32)

# Predefined centroids for demonstration
centroids = np.array([
    [1, 1],
    [5, 5],
    [9, 9],
], dtype=np.float32)

# Assign each vector to its nearest centroid
distances = np.linalg.norm(
    vectors[:, None, :] - centroids[None, :, :],
    axis=2
)

assignments = np.argmin(distances, axis=1)


def exact_search(query, k):
    distances = np.linalg.norm(
        vectors - query, axis=1
    )
    return np.argsort(distances)[:k]


def ivf_search(query, k, nprobe=1):
    centroid_distances = np.linalg.norm(
        centroids - query, axis=1
    )

    selected_clusters = np.argsort(
        centroid_distances
    )[:nprobe]

    candidate_ids = np.where(
        np.isin(assignments, selected_clusters)
    )[0]

    candidate_vectors = vectors[candidate_ids]

    distances = np.linalg.norm(
        candidate_vectors - query, axis=1
    )

    ranked = np.argsort(distances)[:k]

    return candidate_ids[ranked], len(candidate_ids)


query = np.array([3.8, 3.8])
k = 3

exact = exact_search(query, k)

print("Exact results:", exact)

for nprobe in [1, 2, 3]:
    approximate, comparisons = ivf_search(
        query, k, nprobe
    )

    recall = recall_at_k(
        exact, approximate, k
    )

    print(
        f"nprobe={nprobe} | "
        f"Results={approximate} | "
        f"Comparisons={comparisons} | "
        f"Recall={recall:.2f}"
    )
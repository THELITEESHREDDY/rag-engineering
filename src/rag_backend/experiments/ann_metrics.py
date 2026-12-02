def recall_at_k(exact_ids, approximate_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")

    exact = set(exact_ids[:k])
    approximate = set(approximate_ids[:k])

    if not exact:
        return 0.0

    return len(exact & approximate) / len(exact)
import math


def magnitude(vector):
    return math.sqrt(sum(x ** 2 for x in vector))


def dot_product(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match")

    return sum(x * y for x, y in zip(a, b))


def cosine_similarity(a, b):
    dot = dot_product(a, b)

    norm_a = magnitude(a)
    norm_b = magnitude(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine similarity requires nonzero vectors")

    return dot / (norm_a * norm_b)


def euclidean_distance(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match")

    return math.sqrt(
        sum((x - y) ** 2 for x, y in zip(a, b))
    )
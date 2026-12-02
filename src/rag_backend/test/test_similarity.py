import pytest

from similarity import (
    magnitude,
    dot_product,
    cosine_similarity,
    euclidean_distance,
)


def test_magnitude():
    assert magnitude([3, 4]) == pytest.approx(5.0)


def test_dot_product():
    assert dot_product([3, 4], [6, 8]) == 50


def test_cosine_identical_direction():
    assert cosine_similarity(
        [3, 4], [6, 8]
    ) == pytest.approx(1.0)


def test_cosine_orthogonal():
    assert cosine_similarity(
        [1, 0], [0, 1]
    ) == pytest.approx(0.0)


def test_cosine_opposite():
    assert cosine_similarity(
        [1, 0], [-1, 0]
    ) == pytest.approx(-1.0)


def test_euclidean_distance():
    assert euclidean_distance(
        [1, 2], [4, 6]
    ) == pytest.approx(5.0)


def test_identical_vector_distance():
    assert euclidean_distance([3, 4], [3, 4]) == 0


def test_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 2])


@pytest.mark.parametrize(
    "metric",
    [dot_product, cosine_similarity, euclidean_distance]
)
def test_dimension_mismatch(metric):
    with pytest.raises(ValueError):
        metric([1, 2], [1, 2, 3])
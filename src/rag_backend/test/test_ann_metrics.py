import pytest

from experiments.ann_metrics import recall_at_k


def test_perfect_recall():
    assert recall_at_k(
        ["A", "B", "C"],
        ["A", "B", "C"],
        3
    ) == 1.0


def test_partial_recall():
    assert recall_at_k(
        ["A", "B", "C", "D", "E"],
        ["A", "B", "C", "F", "G"],
        5
    ) == 0.6


def test_zero_recall():
    assert recall_at_k(
        ["A", "B"], ["C", "D"], 2
    ) == 0.0


def test_order_independent():
    assert recall_at_k(
        ["A", "B", "C"],
        ["C", "A", "B"],
        3
    ) == 1.0


def test_fewer_than_k():
    assert recall_at_k(
        ["A", "B"], ["A", "B"], 5
    ) == 1.0


def test_empty_ground_truth():
    assert recall_at_k([], [], 3) == 0.0


def test_duplicate_results():
    assert recall_at_k(
        ["A", "B", "C"],
        ["A", "A", "A"],
        3
    ) == pytest.approx(1 / 3)


def test_invalid_k():
    with pytest.raises(ValueError):
        recall_at_k(["A"], ["A"], 0)
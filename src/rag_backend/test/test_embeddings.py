import numpy as np
import pytest

from embeddings import (
    embed_text,
    embed_texts,
    get_embedding_model,
    count_tokens,
)


def test_model_reuse():
    assert get_embedding_model() is get_embedding_model()


def test_single_embedding():
    vector = embed_text("Annual leave policy")

    assert vector.shape == (384,)
    assert np.isfinite(vector).all()


def test_batch_embeddings():
    vectors = embed_texts([
        "Paid leave",
        "Health insurance",
        "Salary policy"
    ])

    assert vectors.shape == (3, 384)
    assert np.isfinite(vectors).all()


def test_normalized_embedding():
    vector = embed_text("Employee benefits")

    assert np.linalg.norm(vector) == pytest.approx(
        1.0, abs=1e-5
    )


def test_empty_batch():
    vectors = embed_texts([])

    assert vectors.shape == (0, 384)


@pytest.mark.parametrize("text", ["", " ", "\n\t"])
def test_empty_text(text):
    with pytest.raises(ValueError):
        embed_text(text)


def test_semantic_relationship():
    query = embed_text("Vacation time")

    documents = embed_texts([
        "Annual paid leave",
        "Computer network security"
    ])

    scores = documents @ query

    assert scores[0] > scores[1]


def test_token_count():
    assert count_tokens("Hello world") > 0


def test_truncation_warning(caplog):
    long_text = "authentication " * 300

    with caplog.at_level("WARNING"):
        embed_text(long_text)

    assert "exceeds embedding token limit" in caplog.text
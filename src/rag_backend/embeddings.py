from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
BATCH_SIZE = 32


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

    if any(not text.strip() for text in texts):
        raise ValueError("Cannot embed empty text")

    model = get_embedding_model()

    for index, text in enumerate(texts):
        token_count = count_tokens(text)

        if token_count > model.max_seq_length:
            logger.warning(
                "Text at index %d exceeds embedding token limit: "
                "%d > %d. Input will be truncated.",
                index,
                token_count,
                model.max_seq_length
            )

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings


def embed_text(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def count_tokens(text: str) -> int:
    model = get_embedding_model()

    token_ids = model.tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )

    return len(token_ids)
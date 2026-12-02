import logging
import numpy as np

from embeddings import (
    embed_text,
    embed_texts,
    count_tokens,
    get_embedding_model,
)

from similarity import cosine_similarity


logging.basicConfig(level=logging.WARNING)

query = "How much vacation time do I get?"

documents = [
    "Employees receive 25 paid leaves annually.",
    "The company provides health insurance.",
    "Employees must wear identity cards."
]

query_vector = embed_text(query)
document_vectors = embed_texts(documents)

print("Query shape:", query_vector.shape)
print("Documents shape:", document_vectors.shape)

print("Query magnitude:", np.linalg.norm(query_vector))

for document, vector in zip(documents, document_vectors):
    score = cosine_similarity(
        query_vector.tolist(),
        vector.tolist()
    )

    print(round(score, 4), document)

long_text = "authentication authorization " * 200

print("Token count:", count_tokens(long_text))
print("Model limit:", get_embedding_model().max_seq_length)

embed_text(long_text)
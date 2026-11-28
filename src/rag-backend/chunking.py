def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and < chunk_size"
        )

    words = text.split()
    chunks = []

    stride = chunk_size - overlap

    for start in range(0, len(words), stride):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


def chunk_document(
    document: dict,
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[dict]:

    text_chunks = chunk_text(
        document["text"],
        chunk_size,
        overlap,
    )

    stride = chunk_size - overlap
    chunks = []

    for index, text in enumerate(text_chunks):
        start = index * stride
        end = start + len(text.split())

        chunks.append({
            "id": f"{document['source']}:{index}",
            "document_id": document["id"],
            "source": document["source"],
            "chunk_index": index,
            "start_word": start,
            "end_word": end,
            "text": text,
        })

    return chunks



def chunk_documents(
    documents: list[dict],
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[dict]:

    all_chunks = []

    for document in documents:
        chunks = chunk_document(
            document,
            chunk_size,
            overlap,
        )

        all_chunks.extend(chunks)

    return all_chunks
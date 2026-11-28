import pytest
from chunking import chunk_text, chunk_document, chunk_documents


def test_chunking_without_overlap():
    assert chunk_text("A B C D E F", 3, 0) == [
        "A B C",
        "D E F",
    ]


def test_chunking_with_overlap():
    assert chunk_text("A B C D E F", 4, 2) == [
        "A B C D",
        "C D E F",
    ]


def test_partial_last_chunk():
    assert chunk_text("A B C D E", 3, 0) == [
        "A B C",
        "D E",
    ]


def test_short_document():
    assert chunk_text("Hello world", 10, 2) == [
        "Hello world"
    ]


def test_empty_document():
    assert chunk_text("", 5, 1) == []


def test_whitespace_only():
    assert chunk_text("   \n\t", 5, 1) == []


def test_no_redundant_trailing_chunk():
    assert chunk_text("A B C D", 4, 2) == [
        "A B C D"
    ]


@pytest.mark.parametrize(
    "size, overlap",
    [
        (0, 0),
        (-1, 0),
        (5, -1),
        (5, 5),
        (5, 6),
    ],
)
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("Hello world", size, overlap)


def test_chunk_metadata():
    document = {
        "id": "policy",
        "source": "policy.txt",
        "text": "A B C D E F",
    }

    chunks = chunk_document(document, 4, 2)

    assert len(chunks) == 2

    assert chunks[0] == {
        "id": "policy.txt:0",
        "document_id": "policy",
        "source": "policy.txt",
        "chunk_index": 0,
        "start_word": 0,
        "end_word": 4,
        "text": "A B C D",
    }

    assert chunks[1]["start_word"] == 2
    assert chunks[1]["end_word"] == 6
    assert chunks[1]["text"] == "C D E F"


def test_unique_chunk_ids():
    document = {
        "id": "policy",
        "source": "policy.txt",
        "text": "A B C D E F",
    }

    chunks = chunk_document(document, 3, 1)

    ids = [chunk["id"] for chunk in chunks]

    assert len(ids) == len(set(ids))


def test_different_file_extensions():
    doc1 = {
        "id": "policy",
        "source": "policy.txt",
        "text": "Sample text",
    }

    doc2 = {
        "id": "policy",
        "source": "policy.pdf",
        "text": "Sample text",
    }

    assert (
        chunk_document(doc1)[0]["id"]
        != chunk_document(doc2)[0]["id"]
    )


def test_empty_document_chunks():
    document = {
        "id": "empty",
        "source": "empty.txt",
        "text": "",
    }

    assert chunk_document(document) == []


def test_chunk_multiple_documents():
    documents = [
        {
            "id": "policy",
            "source": "policy.txt",
            "text": "A B C D E F",
        },
        {
            "id": "benefits",
            "source": "benefits.pdf",
            "text": "G H I J",
        },
    ]

    chunks = chunk_documents(documents, 4, 2)

    assert len(chunks) == 3

    assert chunks[0]["id"] == "policy.txt:0"
    assert chunks[1]["id"] == "policy.txt:1"
    assert chunks[2]["id"] == "benefits.pdf:0"

    assert chunks[2]["document_id"] == "benefits"


def test_chunk_empty_collection():
    assert chunk_documents([]) == []


def test_skip_empty_document():
    documents = [
        {
            "id": "empty",
            "source": "empty.txt",
            "text": "",
        },
        {
            "id": "valid",
            "source": "valid.txt",
            "text": "Valid document content",
        },
    ]

    chunks = chunk_documents(documents)

    assert len(chunks) == 1
    assert chunks[0]["document_id"] == "valid"
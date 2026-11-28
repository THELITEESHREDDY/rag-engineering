from retrieval import retrieve, tokenize

DOCUMENTS = [
    {
        "id": "D1",
        "text": "Employees receive 25 paid leaves annually."
    },
    {
        "id": "D2",
        "text": "Employees can work remotely twice a week."
    }
]


def test_tokenization():
    assert tokenize("The PAID leaves!") == {"paid", "leaves"}


def test_relevant_document():
    results = retrieve("paid leaves", DOCUMENTS)

    assert results[0]["id"] == "D1"
    assert results[0]["score"] == 2


def test_no_matching_documents():
    assert retrieve("maternity policy", DOCUMENTS) == []


def test_top_k():
    results = retrieve("employees", DOCUMENTS, top_k=1)

    assert len(results) == 1


def test_empty_knowledge_base():
    assert retrieve("paid leaves", []) == []
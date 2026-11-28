from ingestion import load_documents


def test_load_documents(tmp_path):
    file = tmp_path / "policy.txt"
    file.write_text("Employees receive 25 paid leaves.")

    documents = load_documents(str(tmp_path))

    assert len(documents) == 1
    assert documents[0]["id"] == "policy"
    assert documents[0]["source"] == "policy.txt"
    assert documents[0]["text"] == "Employees receive 25 paid leaves."


def test_empty_directory(tmp_path):
    assert load_documents(str(tmp_path)) == []
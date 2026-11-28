from ingestion import load_documents


def test_load_documents(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("This is a sample document.", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0]["source"] == "sample.txt"
    assert documents[0]["text"] == "This is a sample document."
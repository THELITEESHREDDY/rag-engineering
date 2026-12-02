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


def test_skip_empty_document(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    assert load_documents(tmp_path) == []


def test_skip_whitespace_document(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("  \n\t", encoding="utf-8")

    assert load_documents(tmp_path) == []


def test_corrupted_pdf_does_not_stop_ingestion(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"This is not a valid PDF")

    valid = tmp_path / "policy.txt"
    valid.write_text("Employees receive 25 paid leaves.")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0]["id"] == "policy"
    assert documents[0]["source"] == "policy.txt"


def test_unsupported_file(tmp_path):
    file = tmp_path / "sample.xyz"
    file.write_text("Unsupported content")

    assert load_documents(tmp_path) == []

def test_ingestion_error_is_logged(tmp_path, caplog):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"Invalid PDF")

    load_documents(tmp_path)

    assert "Failed to process document" in caplog.text
from pathlib import Path

def load_documents(directory: str)->list[dict]:
    documents = []

    for path in sorted(Path(directory).glob("*.txt")):
        documents.append({
            "id" : path.stem,
            "source" : path.name,
            "text" : path.read_text(encoding="utf-8")
        })

    return documents

print(load_documents("data"))
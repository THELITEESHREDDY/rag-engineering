from pathlib import Path
from pypdf import PdfReader
from docx import Document
from preprocessing import clean_text
import logging

logger = logging.getLogger(__name__)

def load_pdf(path: Path) -> str:
    reader = PdfReader(path)

    pages = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    return "\n\n".join(pages)

def load_docx(path: Path) -> str:
    document = Document(path)

    return "\n\n".join(
        paragraph.text
        for paragraph in document.paragraphs
    )

def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")




LOADERS = {
    ".txt": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
}


def load_document(path: Path) -> dict:
    path = Path(path)
    extension = path.suffix.lower()

    loader = LOADERS.get(extension)

    if loader is None:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    raw_text = loader(path)
    cleaned_text = clean_text(raw_text)

    return {
        "id": path.stem,
        "source": path.name,
        "text": cleaned_text,
    }

def load_documents(directory: str | Path) -> list[dict]:
    documents = []

    for path in sorted(Path(directory).iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in LOADERS:
            continue

        try:
            document = load_document(path)

            if not document["text"].strip():
                logger.warning(
                    "Skipping empty document: %s",
                    path.name,
                )
                continue

            documents.append(document)

        except Exception:
            logger.exception(
                "Failed to process document: %s",
                path.name,
            )

    return documents


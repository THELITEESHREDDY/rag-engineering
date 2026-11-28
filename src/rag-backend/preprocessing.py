import re
import unicodedata


def clean_text(text: str) -> str:
    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraphs, remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()  
from preprocessing import clean_text


def test_extra_spaces():
    assert clean_text("Hello    world") == "Hello world"


def test_line_endings():
    assert clean_text("Hello\r\nworld") == "Hello\nworld"


def test_paragraph_preservation():
    assert clean_text("A\n\n\n\nB") == "A\n\nB"


def test_null_characters():
    assert clean_text("Hello\x00 world") == "Hello world"


def test_meaning_preservation():
    text = "Employees are NOT eligible."
    assert clean_text(text) == text


def test_empty_text():
    assert clean_text("   \n\t") == ""


def test_unicode_normalization():
    assert clean_text("Cafe\u0301") == "Café"


def test_idempotency():
    text = "  Hello    world\n\n\nPython  "
    assert clean_text(clean_text(text)) == clean_text(text)
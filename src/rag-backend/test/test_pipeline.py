from unittest.mock import patch
from main import rag

DOCUMENTS = [
    {
        "id": "D1",
        "source": "leave_policy.txt",
        "text": "Employees receive 25 paid leaves annually."
    }
]


@patch("main.generate_answer")
def test_successful_pipeline(mock_generate):
    mock_generate.return_value = "25 paid leaves."

    answer = rag("paid leaves", DOCUMENTS)

    assert answer == "25 paid leaves."
    mock_generate.assert_called_once()

    prompt = mock_generate.call_args.args[0]
    assert "leave_policy.txt" in prompt
    assert "25 paid leaves" in prompt


@patch("main.generate_answer")
def test_no_evidence_skips_llm(mock_generate):
    answer = rag("maternity policy", DOCUMENTS)

    assert answer == "No relevant information found."
    mock_generate.assert_not_called()
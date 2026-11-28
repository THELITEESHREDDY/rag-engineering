from generation import build_prompt


def test_prompt_contains_evidence():
    documents = [
        {
            "source": "leave_policy.txt",
            "text": "Employees receive 25 paid leaves."
        }
    ]

    prompt = build_prompt("How many paid leaves?", documents)

    assert "leave_policy.txt" in prompt
    assert "Employees receive 25 paid leaves." in prompt
    assert "How many paid leaves?" in prompt
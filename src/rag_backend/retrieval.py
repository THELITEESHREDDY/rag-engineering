import re

STOP_WORDS = {
    "how", "many", "do", "i", "get", "the",
    "a", "an", "is", "can", "my", "what",
    "of", "to", "are", "in", "does"
}

def tokenize(text:str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower())) - STOP_WORDS

def retrieve(query: str, documents:list[dict],top_k:int = 3)->list[dict]:
    query_tokens = tokenize(query)
    results = []

    for doc in documents:
        score = len(query_tokens & tokenize(doc["text"]))

        if score > 0:
            results.append({**doc,"score":score})

    results.sort(key=lambda doc: doc["score"], reverse=True)

    return results[:top_k]


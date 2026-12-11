import re

ABSTENTION_ANSWER = "I don't know based on the provided context."
CITATION_PATTERN = r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]"


def validate_citations(answer, retrieved_ids):
    # cited_ids=re.findall(CITATION_PATTERN,answer)
    abstention = {"answer": ABSTENTION_ANSWER, "citations": []}
    
    trimmed_answer = answer.strip()
    if not trimmed_answer:
        return abstention

    matches = re.findall(CITATION_PATTERN, trimmed_answer)

    if not matches:
        return abstention

    allowed_ids = set(retrieved_ids)
    unique_citations = []
    seen = set()
    for cid in matches:
        if cid not in allowed_ids:
            return abstention
        if cid not in seen:
            seen.add(cid)
            unique_citations.append(cid)

    return {
        "answer": trimmed_answer,
        "citations": unique_citations,
    }
    
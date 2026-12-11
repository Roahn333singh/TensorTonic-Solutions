def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """
    Returns the fraction of unique expected ids found in the first k results.
    """
    count=0

    
    if k<len(retrieved_ids):
        retrieved_ids=retrieved_ids[:k]

    set_r=set(retrieved_ids)
    set_e=set(expected_ids)
    i=(set_r & set_e)
    l=len(i)

    return l/len(set_e)
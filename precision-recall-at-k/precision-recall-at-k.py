def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Write code here
    if len(recommended)>k:
        recommended=recommended[:k]
        
    set_r=set(recommended)
    set_re=set(relevant)

    commn=set_r & set_re
    l=len(commn)

    precision=l/k
    recall=l/len(relevant)

    return [precision,recall]

    
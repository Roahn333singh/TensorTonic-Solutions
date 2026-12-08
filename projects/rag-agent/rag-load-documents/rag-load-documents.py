def chunk_document(text, chunk_size, overlap):
    """
    Returns: normalized overlapping text chunks
    """
    # Refunds are accepted within thirty days of delivery.
    lst=list(text.split())
    tokens=len(lst)
    arr=[]
    step=chunk_size-overlap
    for i in range(0,tokens,step):
        arr.append(" ".join(lst[i:i+chunk_size]))
        if i+chunk_size>=tokens:
            break

    return arr
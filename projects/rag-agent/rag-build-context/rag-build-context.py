def build_context(retrieved_chunks, max_words):
    """
    Returns: labeled context containing the longest ranked prefix that fits
    """
    used_words=0
    remaning_words=max_words-used_words
    s=""

    for chnk in range(len(retrieved_chunks)):
        remaning_words=max_words-used_words
        txt_lst=list(retrieved_chunks[chnk]["text"].split())
        length_txt=len(txt_lst)
        if length_txt <= remaning_words:
            s+="".join("\n\n" + "[" + retrieved_chunks[chnk]["id"] + "]" + "\n" + retrieved_chunks[chnk]["text"] )
            used_words+=length_txt

        else:
            break

    if len(s)==0:
        return s
    else:
        s=s.removeprefix("\n\n")
        return s
            
            
            
            
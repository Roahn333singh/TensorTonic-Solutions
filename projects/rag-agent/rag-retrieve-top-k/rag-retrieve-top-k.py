import math
import numpy as np
import copy

def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    output=copy.deepcopy(chunks)

    query=np.array(query_embedding)
    for i in range(len(chunks)):
        embd=np.array(chunks[i]["embedding"])
        if query @ embd ==0:
            output[i]["score"]=0
        else:   
            cosine=(query @ embd)/(np.linalg.norm(query)*np.linalg.norm(embd))
            output[i]["score"]=cosine
       

    output.sort(key=lambda x: x["score"],reverse=True)

    return output[:k]
        
    
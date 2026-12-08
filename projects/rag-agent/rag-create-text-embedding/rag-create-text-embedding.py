import math
import numpy as np
import copy
def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    # [[[3,0],[0,4],[9,9]],[[1,0],[-1,0]]]
    # [[1,1,0],[1,1]]
    # i -> chunk
    # j-> token
    # t -> token vector
    # m-> masked value
    # p -> masked mean
    # Returns accepted
    # Ships in five days
    # sum over all tokens from [2,0] + [2,0]->[4,0]/2->[2,0]/2->[1,0]
    # [3,0]+[0,4]/2 ->[3,4]/2 -> [1.5,2]
    # dict_={}
    chnk=0
    output=copy.deepcopy(chunks)
    for i in range(len(token_embeddings)):
        ei=0
        sum_up=0
        sum_down=0
        round=0
        for j in range(len(token_embeddings[i])):
            sum_up+=np.array(attention_masks[i][j])*token_embeddings[i][j] # 1 * [3,0]
            sum_down+=attention_masks[i][j]
        pi=sum_up/sum_down
        # pi_=pi.tolist()
        for k in pi: 
            round+=k**2
        norm=math.sqrt(round)
        if norm>0:
            ei=pi/norm
        elif norm==0:
            ei= np.zeros(len(pi), dtype=int)

        output[chnk]["embedding"]=ei.tolist()
        chnk+=1
        

    return output

  
                
            
                

    
    
    
    
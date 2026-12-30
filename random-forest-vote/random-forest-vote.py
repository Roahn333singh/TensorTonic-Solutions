from collections import Counter
import numpy as np
from scipy import stats
def random_forest_vote(predictions: list) -> list:
    """
    Returns the majority-vote label for every sample.
    """
    # Write code here
    # arr=[]
    # p_=[]
    # for j in range(len(predictions[0])):
    #     lst=[]
    #     for i in range(len(predictions)):
    #         lst.append(predictions[i][j])
    #     p_.append(lst)
        
            
    # for i in p_:
    #     max=-1
    #     v=-1
    #     c=Counter(i)
        
    #     if len(i)%2==0:
    #         k=list(c.values())
    #         if len(set(k))<=1:
    #             v=sorted(i)[0]
    #         else:
    #             for t in c:
    #                 if c[t] > max or (c[t] == max and t < v):
    #                     max=c[t]
    #                     v=t
    #                 else:
    #                     continue       
    #     else:
    #         for j in c:
    #             if c[j] > max or (c[j] == max and j < v):
    #                 max=c[j]
    #                 v=j
    #             else:
    #                 continue
                    
    #     arr.append(v)
        
        
    # return arr

    predictions=np.array(predictions)

    return stats.mode(predictions,axis=0).mode
    
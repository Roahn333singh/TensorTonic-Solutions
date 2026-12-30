from collections import Counter
import numpy as np
def k_means_centroid_update(points: list, assignments: list, k: int):
    """
    Returns one updated centroid for each cluster.
    """
    points=np.array(points)
    l=len(points)
    arr=[]
    m=0
    assignments=np.array(assignments)
    sorted_indices=np.argsort(assignments)
    points_sorted=points[sorted_indices]
    assignments_sorted=assignments[sorted_indices]
    c=Counter(assignments_sorted)
    
    for i in c:
        r=c[i] #2
        k_=np.sum(points_sorted[m:m+r],axis=0)/r
        arr.append(k_.tolist())
        m+=r
    unq=len(np.unique(assignments_sorted))
    if unq !=k:
        z=k-unq
        for i in range(z):
            arr.append([0.0]*len(points[0]))
        
    return arr 
            
            
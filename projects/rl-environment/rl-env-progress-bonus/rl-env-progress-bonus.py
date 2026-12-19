import math
def progress_bonuses(path: list[list[int]], goal: list[int], discount: float) -> dict:
    """
    Returns each step's progress bonus and their discounted total.
    """
    scores=[]
    bt=[]

    for i in range(len(path)):
        r=abs(goal[0]-path[i][0])
        c=abs(goal[1]-path[i][1])
        scores.append(-(r+c))

    steps=len(path)-1

    for i in range(steps):
        bt.append(discount*scores[i+1] - scores[i])

    return {"bonuses":bt,"discounted_total":sum([(discount**(i))*j for i , j in enumerate(bt)])}
        

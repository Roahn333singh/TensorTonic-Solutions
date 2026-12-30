def summarize_runs(runs: list[dict]) -> dict:
    """
    Returns the success rate, average steps of successful runs, and the interquartile mean of returns.
    """
    success=0
    l=len(runs)
    steps=0
    k=l//4
    for i in runs:
        if i["reached_goal"]==True:
            success+=1
            steps+=i["steps"]

        else:
            continue

    sorted_returns = sorted(d["return"] for d in runs)
    sl=len(sorted_returns)
    m=0
    
    for i in range(k,sl-k):
        m+=sorted_returns[i]

    iqm=m/(sl-2*k)
    ms=None
    if success==0:
        ms=None
    else:
    
        ms=steps/success
        
    return {"success_rate": (success/l), "mean_steps_when_successful":ms , "iqm_return": iqm}
        
        
        

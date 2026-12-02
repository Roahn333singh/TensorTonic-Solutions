def plan_step(running: list[dict], waiting: list[dict], max_batch: int, token_budget: int, chunked: bool) -> dict:
    """
    Returns {request id: tokens to process} for one continuous batching step.
    """
    output={}
    inprocess_token=0
    remaining_budget=token_budget-inprocess_token
    running=sorted(running, key=lambda x: x.get("prompt_left") != 0)
    if chunked:
        attended_batch=0
        for i in running:
            remaining_budget=token_budget-inprocess_token
            attended_batch+=1
            if attended_batch>max_batch:
                break
            for k,v in i.items():
                if k=="prompt_left" and remaining_budget>0:
                    if v==0:
                        inprocess_token+=1
                        # remaining_budget-=1
                        output[i["id"]]=1
                    else:
                        if v>0 and v>=remaining_budget:
                            output[i["id"]]=remaining_budget
                            inprocess_token+=remaining_budget
                            
                        
                        else:    
                            inprocess_token+=v
                            output[i["id"]]=v
                            

        if inprocess_token<token_budget and attended_batch<max_batch:
            # remaining_budget=token_budget-inprocess_token
            for i in waiting:
                attended_batch+=1
                if attended_batch>max_batch:
                    break
                for k ,v in i.items():
                    remaining_budget=token_budget-inprocess_token
                    if remaining_budget==0:
                        return output
                    if k=="prompt_left" and v<=remaining_budget:
                        output[i["id"]]=v
                        inprocess_token+=v
                        # remaining_budget=remaining_budget-v
                    elif k=="prompt_left" and v>remaining_budget:
                        output[i["id"]]=remaining_budget
                        inprocess_token+=remaining_budget
                        
                    
        return output

    else:
        attended_batch=0
        for i in running:
            # remaining_budget=token_budget-inprocess_token
            attended_batch+=1
            if attended_batch>max_batch:
                break
            for k,v in i.items():
                if k=="prompt_left" and remaining_budget>0:
                    if v==0:
                        inprocess_token+=1
                        output[i["id"]]=1
                    else:
                        if v>0 and v>remaining_budget:
                            break
                            
                        
                        else:    
                            inprocess_token+=v
                            output[i["id"]]=v

        if inprocess_token<token_budget and attended_batch<max_batch:
            # remaining_budget=token_budget-inprocess_token
            for i in waiting:
                attended_batch+=1
                if attended_batch>max_batch:
                    break
                for k ,v in i.items(): 
                        # remaining_budget=remaining_budget-v
                    remaining_budget=token_budget-inprocess_token
                    if remaining_budget==0:
                        return output
                    if k=="prompt_left" and v>remaining_budget:
                        return output
                    elif k=="prompt_left" and v<=remaining_budget:
                        output[i["id"]]=v
                        inprocess_token+=v
                        # output[k]=remaining_budget
                        # inprocess_token+=remaining_budget
        
        return output
            
            
                

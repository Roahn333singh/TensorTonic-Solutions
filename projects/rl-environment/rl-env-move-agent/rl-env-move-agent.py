def move(grid: list[str], position: list[int], action: int) -> dict:
    """
    Returns the next position as [row, column] and whether the move was blocked.
    """
    curr_row=position[0]
    curr_col=position[1]

    if action==0:
        if curr_row-1<0 or grid[curr_row-1][curr_col]=="#":
            return {"position":position,"blocked":True}
        else:
            return {"position":[curr_row-1,curr_col],"blocked":False}
        
        
    if action==1:
        if curr_col+1>len(grid[0])-1 or grid[curr_row][curr_col+1]=="#":
            return {"position":position,"blocked":True}
        else:
            return {"position":[curr_row,curr_col+1],"blocked":False}
        

    if action==2:
        if curr_row+1>len(grid)-1 or grid[curr_row+1][curr_col]=="#":
            return {"position":position,"blocked":True}
        else:
            return {"position":[curr_row+1,curr_col],"blocked":False}

    if action==3:
        if curr_col-1<0 or grid[curr_row][curr_col-1]=="#":
            return {"position":position,"blocked":True}
        else:
            return {"position":[curr_row,curr_col-1],"blocked":False}

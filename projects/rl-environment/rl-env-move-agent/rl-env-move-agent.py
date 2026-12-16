def move(grid: list[str], position: list[int], action: int) -> dict:
    """
    Returns the next position as [row, column] and whether the move was blocked.
    """
    curr_row=position[0]
    curr_col=position[1]
    
    if action == 0 and curr_row - 1 >=0: # move up
        if grid[curr_row - 1][curr_col] and grid[curr_row - 1][curr_col] != "#":
            return {"position":[curr_row-1,curr_col],"blocked":False}
        else:
            return {"position":[curr_row,curr_col],"blocked":True}
            
    elif action == 1 and curr_col+1 <= len(grid[0])-1: # move right
        if grid[curr_row][curr_col+1] and grid[curr_row][curr_col+1] != "#":
            return {"position":[curr_row,curr_col+1],"blocked":False}
        else:
            return {"position":[curr_row,curr_col],"blocked":True}
    elif action == 2 and curr_row + 1 <= len(grid)-1: # move down
        if grid[curr_row + 1][curr_col] and grid[curr_row + 1][curr_col] != "#":
            return {"position":[curr_row+1,curr_col],"blocked":False}
        else:
            return {"position":[curr_row,curr_col],"blocked":True}


    elif action == 3 and curr_col-1 >=0: # move left
        if grid[curr_row][curr_col-1] and grid[curr_row][curr_col-1] != "#":
            return {"position":[curr_row,curr_col-1],"blocked":False}
        
        else:
            return {"position":[curr_row,curr_col],"blocked":True}

    else:

        return {"position":[curr_row,curr_col],"blocked":True}
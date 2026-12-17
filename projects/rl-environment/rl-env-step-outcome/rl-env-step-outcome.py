def step_outcome(grid: list[str], position: list[int], steps_taken: int, time_limit: int, goal_reward: float, step_reward: float) -> dict:
    """
    Returns the step's reward and whether the episode terminated or was truncated.
    """
    r=position[0]
    c=position[1]
    if grid[r][c] != "G" and steps_taken>=time_limit:
        return {"reward":step_reward,"terminated":False,"truncated":True}
    elif grid[r][c] != "G" and steps_taken<time_limit:
        return {"reward":step_reward,"terminated":False,"truncated":False}

    else:
        return {"reward":goal_reward,"terminated":True,"truncated":False}

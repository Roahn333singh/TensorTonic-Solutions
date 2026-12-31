def schedule_pipeline(tasks: list, resource_budget: int) -> list:
    """Returns a list of schedule dictionaries."""
    task_map = {task["name"]: task for task in tasks}
    unscheduled = set(task_map.keys())
    running = {}  # {task_name: end_time}
    completed = set()
    schedule = []

    current_time = 0
    available_resources = resource_budget

    while unscheduled or running:
        # 1. Complete every running task whose end time has been reached.
        finished = [name for name, end_time in running.items() if end_time <= current_time]
        for name in finished:
            available_resources += task_map[name]["resources"]
            completed.add(name)
            del running[name]

        # 2. Collect ready unscheduled tasks and sort them alphabetically.
        ready_tasks = [
            task_map[name]
            for name in unscheduled
            if all(dep in completed for dep in task_map[name]["depends_on"])
        ]
        ready_tasks.sort(key=lambda task: task["name"])

        # 3. Greedily start each ready task that fits the remaining resource budget.
        for task in ready_tasks:
            req = task["resources"]
            if req <= available_resources:
                name = task["name"]
                available_resources -= req
                running[name] = current_time + task["duration"]
                unscheduled.remove(name)
                schedule.append({
                    "task_name": name,
                    "start_time": current_time,
                })

        # 4. Advance time to the next running-task completion.
        if running:
            current_time = min(running.values())

    schedule.sort(key=lambda item: (item["start_time"], item["task_name"]))
    return schedule
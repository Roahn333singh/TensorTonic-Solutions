def retraining_policy(daily_stats: list, config: dict) -> list:
    """Returns a list of retraining day numbers."""
    drift_threshold = config["drift_threshold"]
    performance_threshold = config["performance_threshold"]
    max_staleness = config["max_staleness"]
    cooldown = config["cooldown"]
    retrain_cost = config["retrain_cost"]
    remaining_budget = config["budget"]

    # Initialize so the initial cooldown is already satisfied.
    last_retrain_day = -cooldown
    days_since_retrain = 0
    retrain_days = []

    for stat in daily_stats:
        day = stat["day"]
        drift_score = stat["drift_score"]
        performance = stat["performance"]

        # Increment staleness before checking each day's triggers.
        days_since_retrain += 1

        triggered = (
            drift_score > drift_threshold
            or performance < performance_threshold
            or days_since_retrain >= max_staleness
        )
        can_retrain = (
            day - last_retrain_day >= cooldown
            and remaining_budget >= retrain_cost
        )

        if triggered and can_retrain:
            retrain_days.append(day)
            remaining_budget -= retrain_cost
            last_retrain_day = day
            days_since_retrain = 0

    return retrain_days
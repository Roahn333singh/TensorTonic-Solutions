def priority_replay_sample(priorities: list, alpha: float, beta: float) -> list:
    """
    Returns sampling probabilities and normalized importance weights.
    """
    n = len(priorities)
    powered = [float(p) ** alpha for p in priorities]
    total = sum(powered)

    probs = [p / total for p in powered]

    raw_weights = [(n * prob) ** (-beta) for prob in probs]
    max_weight = max(raw_weights)
    normalized_weights = [w / max_weight for w in raw_weights]

    return [probs, normalized_weights]
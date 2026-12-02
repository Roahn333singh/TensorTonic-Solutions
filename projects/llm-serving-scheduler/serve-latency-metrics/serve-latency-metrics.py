import math


def serving_metrics(requests: list[dict]) -> dict:
    """
    Returns latency percentiles and throughput for a finished serving run.
    """
    def percentile(values: list[float], p: float) -> float:
        sorted_vals = sorted(values)
        m = len(sorted_vals)
        k = max(1, math.ceil(p / 100 * m))
        return float(sorted_vals[k - 1])

    ttfts = []
    tpots = []
    tbts = []
    e2es = []

    total_tokens = 0
    earliest_arrival = float("inf")
    latest_token = float("-inf")

    for req in requests:
        arrival = req["arrival_ms"]
        tokens = req["token_ms"]

        ttfts.append(tokens[0] - arrival)
        e2es.append(tokens[-1] - arrival)

        if len(tokens) >= 2:
            tpots.append((tokens[-1] - tokens[0]) / (len(tokens) - 1))
            for t1, t2 in zip(tokens, tokens[1:]):
                tbts.append(t2 - t1)

        total_tokens += len(tokens)
        earliest_arrival = min(earliest_arrival, arrival)
        latest_token = max(latest_token, tokens[-1])

    span_seconds = (latest_token - earliest_arrival) / 1000.0
    throughput = float(total_tokens / span_seconds)

    return {
        "ttft_p50": percentile(ttfts, 50),
        "ttft_p99": percentile(ttfts, 99),
        "tpot_p50": percentile(tpots, 50) if tpots else None,
        "tbt_p99": percentile(tbts, 99) if tbts else None,
        "e2e_p99": percentile(e2es, 99),
        "throughput_tok_s": throughput,
    }
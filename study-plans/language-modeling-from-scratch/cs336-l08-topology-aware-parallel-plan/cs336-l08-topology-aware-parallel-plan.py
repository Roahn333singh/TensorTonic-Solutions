def topology_aware_parallel_plan(
    num_gpus: int,
    gpus_per_node: int,
    model_state_bytes: int,
    activation_bytes_per_sample: int,
    global_batch_size: int,
    sequence_length: int,
    memory_per_gpu: int,
    min_context_parallel: int,
) -> dict | None:
    """
    Returns the best feasible plan dict, or None if no plan fits.
    """
    best_score = None
    best_plan = None

    def ceil_div(num: int, den: int) -> int:
        q, r = divmod(num, den)
        return q + (1 if r else 0)

    # Enumerate all positive integer factorizations d * t * p * c == num_gpus
    for d in range(1, num_gpus + 1):
        if num_gpus % d != 0 or global_batch_size % d != 0:
            continue
        rem_after_d = num_gpus // d
        micro_batch_size = global_batch_size // d

        for t in range(1, rem_after_d + 1):
            if rem_after_d % t != 0 or t > gpus_per_node:
                continue
            rem_after_t = rem_after_d // t

            for p in range(1, rem_after_t + 1):
                if rem_after_t % p != 0:
                    continue
                c = rem_after_t // p

                # Check context parallelism and single-node constraints
                if c < min_context_parallel:
                    continue
                if sequence_length % c != 0:
                    continue
                if t * c > gpus_per_node:
                    continue

                # Per-GPU memory estimates (exact integer ceiling division)
                m_s = ceil_div(model_state_bytes, t * p)
                m_a = ceil_div(activation_bytes_per_sample * micro_batch_size, t * c)
                total_mem = m_s + m_a

                if total_mem > memory_per_gpu:
                    continue

                # Inter-node and intra-node communication estimates (floats)
                inter_node = 2.0 * m_s * (d - 1) / d + m_a * (p - 1) / p
                intra_node = 2.0 * m_a * ((t - 1) / t + (c - 1) / c)

                score = (inter_node, intra_node, p, -d, t, c)

                if best_score is None or score < best_score:
                    best_score = score
                    best_plan = {
                        "data_parallel": d,
                        "tensor_parallel": t,
                        "pipeline_parallel": p,
                        "context_parallel": c,
                        "estimated_memory_bytes": int(total_mem),
                        "inter_node_bytes": float(inter_node),
                        "intra_node_bytes": float(intra_node),
                    }

    return best_plan
import numpy as np


def bank_conflict_analysis(byte_addresses: np.ndarray, num_banks: int = 32, bank_width_bytes: int = 4) -> dict:
    """
    Returns a dict of int64 arrays: bank_ids and conflict_degree.
    """
    addrs = np.asarray(byte_addresses, dtype=np.int64)
    bank_ids = (addrs // bank_width_bytes) % num_banks

    conflict_degree = np.empty_like(bank_ids)
    for b in np.unique(bank_ids):
        mask = bank_ids == b
        conflict_degree[mask] = np.unique(addrs[mask]).size

    return {
        "bank_ids": bank_ids.astype(np.int64),
        "conflict_degree": conflict_degree.astype(np.int64),
    }
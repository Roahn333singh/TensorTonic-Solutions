import numpy as np


def shared_path_gradient_accumulation(leaves: list, operations: list, output_id: str) -> dict:
    """
    Returns a dictionary of reachable leaf IDs and their float gradients.
    """
    leaf_ids = [leaf["id"] for leaf in leaves]
    leaf_set = set(leaf_ids)

    # Edge case: output is a leaf itself
    if output_id in leaf_set:
        return {output_id: float(np.float64(1.0))}

    ops_by_id = {op["id"]: op for op in operations}

    # 1. Find all operations reachable from output_id (reverse traversal)
    reachable_ops = set()
    stack = [output_id]
    while stack:
        node_id = stack.pop()
        if node_id in ops_by_id and node_id not in reachable_ops:
            reachable_ops.add(node_id)
            stack.extend(ops_by_id[node_id]["parents"])

    # 2. Topological order of reachable operations via post-order DFS
    visited = set()
    topo_order = []

    def dfs(node_id: str) -> None:
        if node_id not in ops_by_id or node_id in visited:
            return
        visited.add(node_id)
        for parent_id in ops_by_id[node_id]["parents"]:
            dfs(parent_id)
        topo_order.append(node_id)

    dfs(output_id)

    # 3. Forward pass in float64
    values = {
        leaf["id"]: np.float64(leaf["value"])
        for leaf in leaves
    }

    for op_id in topo_order:
        op = ops_by_id[op_id]
        op_type = op["op"]
        parents = op["parents"]

        if op_type == "add":
            values[op_id] = values[parents[0]] + values[parents[1]]
        elif op_type == "mul":
            values[op_id] = values[parents[0]] * values[parents[1]]
        elif op_type == "tanh":
            values[op_id] = np.tanh(values[parents[0]])
        else:
            raise ValueError(f"Unsupported operation: {op_type}")

    # 4. Backward pass (accumulate per parent position, not deduplicated)
    grads = {output_id: np.float64(1.0)}

    def add_grad(node_id: str, delta: np.float64) -> None:
        grads[node_id] = grads.get(node_id, np.float64(0.0)) + delta

    for op_id in reversed(topo_order):
        op = ops_by_id[op_id]
        op_type = op["op"]
        parents = op["parents"]
        g = grads.get(op_id, np.float64(0.0))

        if op_type == "add":
            add_grad(parents[0], g)
            add_grad(parents[1], g)
        elif op_type == "mul":
            p0, p1 = parents[0], parents[1]
            add_grad(p0, g * values[p1])
            add_grad(p1, g * values[p0])
        elif op_type == "tanh":
            p0 = parents[0]
            t = values[op_id]       # output tanh(x), not input x
            add_grad(p0, g * (np.float64(1.0) - t * t))
        else:
            raise ValueError(f"Unsupported operation: {op_type}")

    # 5. Return reachable leaves in original leaf order
    return {
        leaf_id: float(grads[leaf_id])
        for leaf_id in leaf_ids
        if leaf_id in grads
    }
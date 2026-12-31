import math


def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """Returns a dictionary of metrics."""
    n = len(y_true)

    if system_type == "classification":
        tp = fp = fn = tn = 0
        for true_val, pred_val in zip(y_true, y_pred):
            if pred_val == 1 and true_val == 1:
                tp += 1
            elif pred_val == 1 and true_val == 0:
                fp += 1
            elif pred_val == 0 and true_val == 1:
                fn += 1
            else:
                tn += 1

        accuracy = (tp + tn) / n

        prec_denom = tp + fp
        precision = (tp / prec_denom) if prec_denom != 0 else 0.0

        rec_denom = tp + fn
        recall = (tp / rec_denom) if rec_denom != 0 else 0.0

        f1_denom = precision + recall
        f1 = (2 * precision * recall / f1_denom) if f1_denom != 0 else 0.0

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    if system_type == "regression":
        abs_error_sum = 0.0
        sq_error_sum = 0.0
        for true_val, pred_val in zip(y_true, y_pred):
            diff = true_val - pred_val
            abs_error_sum += abs(diff)
            sq_error_sum += diff * diff

        mae = abs_error_sum / n
        rmse = math.sqrt(sq_error_sum / n)

        return {
            "mae": mae,
            "rmse": rmse,
        }

    if system_type == "ranking":
        # Python's Timsort is stable, so ties in y_pred preserve original input order.
        ranked_indices = sorted(range(n), key=lambda i: y_pred[i], reverse=True)
        top_3_indices = ranked_indices[:3]

        hits_at_3 = sum(1 for i in top_3_indices if y_true[i] == 1)
        total_positives = sum(1 for t in y_true if t == 1)

        precision_at_3 = hits_at_3 / 3.0
        recall_at_3 = (hits_at_3 / total_positives) if total_positives != 0 else 0.0

        return {
            "precision_at_3": precision_at_3,
            "recall_at_3": recall_at_3,
        }

    raise ValueError(f"Unsupported system_type: {system_type}")
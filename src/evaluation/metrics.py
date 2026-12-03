
import math


def _validate_k(k):
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")


def _unique_items(items):
    """Remove duplicate items while preserving their original order."""

    return list(dict.fromkeys(items))


def precision_at_k(recommended_items, relevant_items, k=10):
    """Calculate the proportion of top-k recommendations that are relevant."""

    _validate_k(k)

    recommended = _unique_items(recommended_items)[:k]
    relevant = set(relevant_items)

    hits = sum(
        1 for item in recommended
        if item in relevant
    )

    return hits / k


def recall_at_k(recommended_items, relevant_items, k=10):
    """Calculate the proportion of relevant items retrieved in top-k."""

    _validate_k(k)

    relevant = set(relevant_items)

    if not relevant:
        return 0.0

    recommended = _unique_items(recommended_items)[:k]

    hits = sum(
        1 for item in recommended
        if item in relevant
    )

    return hits / len(relevant)


def average_precision_at_k(
    recommended_items,
    relevant_items,
    k=10
):
    """Calculate average precision at k."""

    _validate_k(k)

    relevant = set(relevant_items)

    if not relevant:
        return 0.0

    recommended = _unique_items(recommended_items)[:k]

    hits = 0
    precision_sum = 0.0

    for rank, item in enumerate(recommended, start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / rank

    denominator = min(len(relevant), k)

    return precision_sum / denominator


def ndcg_at_k(recommended_items, relevant_items, k=10):
    """Calculate normalized discounted cumulative gain at k."""

    _validate_k(k)

    relevant = set(relevant_items)

    if not relevant:
        return 0.0

    recommended = _unique_items(recommended_items)[:k]

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(recommended, start=1)
        if item in relevant
    )

    ideal_hits = min(len(relevant), k)

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / ideal_dcg

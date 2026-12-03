
import math

import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    average_precision_at_k,
    ndcg_at_k
)


def test_precision_at_k():
    recommendations = [10, 20, 30, 40, 50]
    relevant = {10, 30, 60}

    assert precision_at_k(recommendations, relevant, k=5) == pytest.approx(0.4)


def test_recall_at_k():
    recommendations = [10, 20, 30, 40, 50]
    relevant = {10, 30, 60}

    assert recall_at_k(recommendations, relevant, k=5) == pytest.approx(
        2 / 3
    )


def test_average_precision_at_k():
    recommendations = [10, 20, 30, 40, 50]
    relevant = {10, 30, 60}

    assert average_precision_at_k(
        recommendations,
        relevant,
        k=5
    ) == pytest.approx(5 / 9)


def test_ndcg_at_k():
    recommendations = [10, 20, 30, 40, 50]
    relevant = {10, 30, 60}

    expected = (
        1 + 1 / math.log2(4)
    ) / (
        1 + 1 / math.log2(3) + 1 / math.log2(4)
    )

    assert ndcg_at_k(
        recommendations,
        relevant,
        k=5
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "metric",
    [
        precision_at_k,
        recall_at_k,
        average_precision_at_k,
        ndcg_at_k
    ]
)
def test_metrics_return_zero_for_empty_recommendations(metric):
    assert metric([], {10, 20}, k=5) == 0.0


@pytest.mark.parametrize(
    "metric",
    [
        precision_at_k,
        recall_at_k,
        average_precision_at_k,
        ndcg_at_k
    ]
)
def test_metrics_return_zero_for_no_relevant_items(metric):
    assert metric([10, 20, 30], set(), k=5) == 0.0


@pytest.mark.parametrize(
    "invalid_k",
    [0, -1, 1.5, True, "5"]
)
def test_metrics_reject_invalid_k(invalid_k):
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k([10], {10}, k=invalid_k)


def test_precision_uses_k_as_denominator():
    assert precision_at_k([10], {10}, k=5) == pytest.approx(0.2)


def test_recall_is_one_when_all_relevant_items_are_retrieved():
    assert recall_at_k([10, 20], {10, 20}, k=5) == pytest.approx(1.0)


def test_duplicate_recommendations_do_not_increase_recall():
    assert recall_at_k([10, 10, 10], {10, 20}, k=3) == pytest.approx(0.5)

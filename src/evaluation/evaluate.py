
import pandas as pd

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    average_precision_at_k,
    ndcg_at_k
)


def get_evaluation_users(
    test_ratings,
    relevance_threshold=4.0
):
    """
    Identify users with at least one relevant held-out item.

    Returns:
        eligible_users: Users with relevant test items.
        all_users: All users represented in the test data.
    """

    required_columns = {"userId", "movieId", "rating"}

    if not required_columns.issubset(test_ratings.columns):
        raise ValueError("Test ratings are missing required columns.")

    if not 0.0 <= relevance_threshold <= 5.0:
        raise ValueError("Invalid relevance threshold.")

    if test_ratings.empty:
        raise ValueError("Test ratings are empty.")

    all_users = sorted(test_ratings["userId"].unique())

    relevant = test_ratings[
        test_ratings["rating"] >= relevance_threshold
    ]

    eligible_users = sorted(relevant["userId"].unique())

    return eligible_users, all_users


def evaluate_recommender(
    recommender,
    test_ratings,
    k=10,
    relevance_threshold=4.0,
    user_ids=None
):
    """
    Evaluate a recommender using a fixed set of eligible users.

    The recommender must accept user_id and top_n and return
    a DataFrame containing a movieId column.
    """

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    if not 0.0 <= relevance_threshold <= 5.0:
        raise ValueError("Invalid relevance threshold.")

    eligible_users, all_users = get_evaluation_users(
        test_ratings,
        relevance_threshold
    )

    if user_ids is None:
        users = eligible_users
    else:
        users = sorted(set(user_ids))

        invalid_users = set(users) - set(eligible_users)

        if invalid_users:
            raise ValueError(
                "user_ids contains users without relevant test items."
            )

    results = []

    for user_id in users:
        user_test = test_ratings[
            test_ratings["userId"] == user_id
        ]

        relevant_items = set(
            user_test.loc[
                user_test["rating"] >= relevance_threshold,
                "movieId"
            ]
        )

        recommendations = recommender(user_id, k)

        if not isinstance(recommendations, pd.DataFrame):
            raise TypeError(
                "Recommender must return a pandas DataFrame."
            )

        if "movieId" not in recommendations.columns:
            raise ValueError(
                "Recommender output must contain movieId."
            )

        recommended_items = (
            recommendations["movieId"]
            .drop_duplicates()
            .head(k)
            .tolist()
        )

        results.append({
            "userId": user_id,
            "precision": precision_at_k(
                recommended_items, relevant_items, k
            ),
            "recall": recall_at_k(
                recommended_items, relevant_items, k
            ),
            "map": average_precision_at_k(
                recommended_items, relevant_items, k
            ),
            "ndcg": ndcg_at_k(
                recommended_items, relevant_items, k
            )
        })

    columns = [
        "userId",
        "precision",
        "recall",
        "map",
        "ndcg"
    ]

    results_df = pd.DataFrame(results, columns=columns)

    results_df.attrs["total_test_users"] = len(all_users)
    results_df.attrs["eligible_users"] = len(eligible_users)
    results_df.attrs["excluded_users"] = (
        len(all_users) - len(eligible_users)
    )
    results_df.attrs["evaluated_users"] = len(results_df)

    return results_df


def summarize_evaluation(results):
    """Summarize ranking metrics and evaluation coverage."""

    metric_columns = [
        "precision",
        "recall",
        "map",
        "ndcg"
    ]

    if results.empty:
        raise ValueError("No evaluation results are available.")

    missing = set(metric_columns) - set(results.columns)

    if missing:
        raise ValueError(
            f"Evaluation results are missing columns: {missing}"
        )

    summary = results[metric_columns].mean().to_frame(
        name="mean_score"
    )

    summary.loc["total_test_users"] = results.attrs.get(
        "total_test_users", len(results)
    )

    summary.loc["eligible_users"] = results.attrs.get(
        "eligible_users", len(results)
    )

    summary.loc["excluded_users"] = results.attrs.get(
        "excluded_users", 0
    )

    summary.loc["evaluated_users"] = len(results)

    return summary

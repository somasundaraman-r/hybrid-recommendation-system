
import pandas as pd


def chronological_train_test_split(ratings):
    """
    Hold out each user's latest rating for testing.

    Users with fewer than two ratings remain in training
    because they cannot contribute to both training and testing.
    """

    required_columns = {"userId", "movieId", "rating", "timestamp"}

    if not required_columns.issubset(ratings.columns):
        raise ValueError("Ratings data is missing required columns.")

    if ratings.empty:
        raise ValueError("Ratings dataset is empty.")

    ordered = ratings.sort_values(
        ["userId", "timestamp", "movieId"]
    ).copy()

    user_counts = ordered.groupby("userId")["movieId"].transform("count")

    eligible = ordered[user_counts >= 2]

    test = eligible.groupby("userId", sort=False).tail(1)

    train = ordered.drop(index=test.index)

    train = train.sort_values(
        ["userId", "timestamp", "movieId"]
    ).reset_index(drop=True)

    test = test.sort_values(
        ["userId", "timestamp", "movieId"]
    ).reset_index(drop=True)

    return train, test

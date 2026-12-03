
import pandas as pd


def build_popularity_recommender(
    ratings,
    minimum_ratings=20
):
    """
    Rank movies using Bayesian average rating.

    Movies with fewer than minimum_ratings are excluded
    from the ranking.
    """

    required_columns = {"movieId", "rating"}

    if not required_columns.issubset(ratings.columns):
        raise ValueError("Ratings data is missing required columns.")

    if ratings.empty:
        raise ValueError("Ratings data is empty.")

    if minimum_ratings < 1:
        raise ValueError("minimum_ratings must be at least 1.")

    global_mean = ratings["rating"].mean()

    movie_stats = (
        ratings.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
    )

    movie_stats.columns = [
        "movieId",
        "average_rating",
        "rating_count"
    ]

    movie_stats["popularity_score"] = (
        movie_stats["rating_count"]
        / (movie_stats["rating_count"] + minimum_ratings)
        * movie_stats["average_rating"]
        +
        minimum_ratings
        / (movie_stats["rating_count"] + minimum_ratings)
        * global_mean
    )

    movie_stats = movie_stats[
        movie_stats["rating_count"] >= minimum_ratings
    ]

    return movie_stats.sort_values(
        ["popularity_score", "rating_count"],
        ascending=[False, False]
    ).reset_index(drop=True)

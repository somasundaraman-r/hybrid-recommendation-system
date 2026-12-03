
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def recommend_content_based(
    user_id,
    ratings,
    movies,
    feature_matrix,
    top_n=10
):
    """
    Recommend unrated movies using a weighted user content profile.

    User preferences are inferred from movies rated 4.0 or higher.
    """

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    required_columns = {"userId", "movieId", "rating"}

    if not required_columns.issubset(ratings.columns):
        raise ValueError("Ratings data is missing required columns.")

    if "movieId" not in movies.columns:
        raise ValueError("Movie metadata is missing movieId.")

    if movies.empty:
        return pd.DataFrame(columns=["movieId", "score"])

    movie_ids = movies["movieId"].to_numpy()

    if feature_matrix.shape[0] != len(movie_ids):
        raise ValueError(
            "Feature matrix and movie metadata do not match."
        )

    if len(np.unique(movie_ids)) != len(movie_ids):
        raise ValueError("Movie metadata contains duplicate movie IDs.")

    rated = ratings[ratings["userId"] == user_id]
    rated_ids = set(rated["movieId"])

    positive = rated[rated["rating"] >= 4.0]

    if positive.empty:
        return pd.DataFrame(columns=["movieId", "score"])

    id_to_index = {
        movie_id: index
        for index, movie_id in enumerate(movie_ids)
    }

    positive = positive[
        positive["movieId"].isin(id_to_index)
    ]

    if positive.empty:
        return pd.DataFrame(columns=["movieId", "score"])

    indices = positive["movieId"].map(
        id_to_index
    ).to_numpy()

    weights = (
        positive["rating"].to_numpy(dtype=float) - 3.0
    )

    weighted_features = feature_matrix[indices].multiply(
        weights[:, None]
    )

    user_profile = np.asarray(
        weighted_features.sum(axis=0) / weights.sum()
    )

    scores = cosine_similarity(
        user_profile,
        feature_matrix
    ).ravel()

    recommendations = pd.DataFrame({
        "movieId": movie_ids,
        "score": scores
    })

    recommendations = recommendations[
        ~recommendations["movieId"].isin(rated_ids)
    ]

    return recommendations.sort_values(
        ["score", "movieId"],
        ascending=[False, True]
    ).head(top_n).reset_index(drop=True)

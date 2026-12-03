
import numpy as np
import pandas as pd

from src.recommenders.content_based import recommend_content_based


def _rank_normalize(recommendations):
    """Convert recommendation scores into comparable ranking scores."""

    if recommendations.empty:
        return pd.DataFrame(
            columns=["movieId", "normalized_score"]
        )

    ranked = recommendations[
        ["movieId", "score"]
    ].copy()

    ranked = ranked.drop_duplicates("movieId")

    ranked["rank"] = ranked["score"].rank(
        method="first",
        ascending=False
    )

    denominator = max(len(ranked) - 1, 1)

    ranked["normalized_score"] = (
        1.0 - (ranked["rank"] - 1) / denominator
    )

    return ranked[
        ["movieId", "normalized_score"]
    ]


def recommend_hybrid(
    user_id,
    ratings,
    movies,
    feature_matrix,
    popularity_rankings,
    collaborative_model,
    top_n=10,
    candidate_limit=200,
    weights=None
):
    """
    Generate hybrid recommendations using popularity,
    content-based filtering, and collaborative filtering.
    """

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if candidate_limit < top_n:
        raise ValueError(
            "candidate_limit must be at least top_n."
        )

    required_ratings = {"userId", "movieId", "rating"}
    required_popularity = {"movieId", "popularity_score"}

    if not required_ratings.issubset(ratings.columns):
        raise ValueError("Ratings data is missing required columns.")

    if not required_popularity.issubset(
        popularity_rankings.columns
    ):
        raise ValueError(
            "Popularity rankings are missing required columns."
        )

    if weights is None:
        weights = {
            "popularity": 0.25,
            "content": 0.35,
            "collaborative": 0.40
        }

    required_weights = {
        "popularity",
        "content",
        "collaborative"
    }

    if set(weights) != required_weights:
        raise ValueError(
            "Weights must contain popularity, content, "
            "and collaborative."
        )

    weight_values = np.array(
        list(weights.values()),
        dtype=float
    )

    if (
        not np.isfinite(weight_values).all()
        or (weight_values < 0).any()
        or weight_values.sum() <= 0
    ):
        raise ValueError(
            "Weights must be finite, non-negative, "
            "and have a positive total."
        )

    total_weight = weight_values.sum()

    normalized_weights = {
        name: value / total_weight
        for name, value in weights.items()
    }

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    # Popularity recommendations.
    popularity = popularity_rankings[
        ~popularity_rankings["movieId"].isin(rated_ids)
    ].head(candidate_limit)

    popularity = popularity.rename(
        columns={"popularity_score": "score"}
    )

    popularity = _rank_normalize(popularity)

    # Content-based recommendations.
    content = recommend_content_based(
        user_id=user_id,
        ratings=ratings,
        movies=movies,
        feature_matrix=feature_matrix,
        top_n=candidate_limit
    )

    content = _rank_normalize(content)

    # Collaborative recommendations.
    collaborative = collaborative_model.recommend(
        user_id=user_id,
        top_n=candidate_limit
    )

    collaborative = _rank_normalize(collaborative)

    # Combine the candidate movies from all three recommenders.
    candidate_ids = set(popularity["movieId"])
    candidate_ids.update(content["movieId"])
    candidate_ids.update(collaborative["movieId"])

    if not candidate_ids:
        return pd.DataFrame(
            columns=[
                "movieId",
                "hybrid_score",
                "popularity_score",
                "content_score",
                "collaborative_score"
            ]
        )

    combined = pd.DataFrame({
        "movieId": sorted(candidate_ids)
    })

    combined = combined.merge(
        popularity.rename(
            columns={"normalized_score": "popularity_score"}
        ),
        on="movieId",
        how="left"
    )

    combined = combined.merge(
        content.rename(
            columns={"normalized_score": "content_score"}
        ),
        on="movieId",
        how="left"
    )

    combined = combined.merge(
        collaborative.rename(
            columns={
                "normalized_score": "collaborative_score"
            }
        ),
        on="movieId",
        how="left"
    )

    score_columns = [
        "popularity_score",
        "content_score",
        "collaborative_score"
    ]

    combined[score_columns] = (
        combined[score_columns].fillna(0.0)
    )

    combined["hybrid_score"] = (
        normalized_weights["popularity"]
        * combined["popularity_score"]
        +
        normalized_weights["content"]
        * combined["content_score"]
        +
        normalized_weights["collaborative"]
        * combined["collaborative_score"]
    )

    # Ensure no previously rated movies are recommended.
    combined = combined[
        ~combined["movieId"].isin(rated_ids)
    ]

    return combined.sort_values(
        ["hybrid_score", "movieId"],
        ascending=[False, True]
    ).head(top_n).reset_index(drop=True)

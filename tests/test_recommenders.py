
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_content_features
from src.recommenders.popularity import build_popularity_recommender
from src.recommenders.content_based import recommend_content_based
from src.recommenders.collaborative import ItemItemCollaborativeRecommender
from src.recommenders.hybrid import recommend_hybrid


@pytest.fixture
def sample_data():
    ratings = pd.DataFrame({
        "userId": [
            1, 1, 1, 1,
            2, 2, 2, 2,
            3, 3, 3, 3,
            4, 4, 4, 4
        ],
        "movieId": [
            10, 20, 30, 40,
            10, 20, 50, 60,
            10, 30, 50, 70,
            20, 40, 60, 70
        ],
        "rating": [
            5.0, 4.5, 2.0, 3.0,
            4.5, 5.0, 4.0, 3.5,
            4.0, 4.5, 4.5, 3.0,
            4.5, 4.0, 3.5, 5.0
        ],
        "timestamp": [
            100, 200, 300, 400,
            100, 200, 300, 400,
            100, 200, 300, 400,
            100, 200, 300, 400
        ]
    })

    movies = pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50, 60, 70, 80],
        "title": [
            "Space Adventure (2000)",
            "Space Journey (2001)",
            "Romantic Story (2002)",
            "Romantic Journey (2003)",
            "Space Galaxy (2004)",
            "Drama Story (2005)",
            "Drama Journey (2006)",
            "Space Mission (2007)"
        ],
        "genres": [
            "Adventure|Sci-Fi",
            "Adventure|Sci-Fi",
            "Romance",
            "Romance",
            "Adventure|Sci-Fi",
            "Drama",
            "Drama",
            "Adventure|Sci-Fi"
        ]
    })

    return ratings, movies


@pytest.fixture
def content_components(sample_data):
    ratings, movies = sample_data

    movie_features, vectorizers, feature_matrix = (
        build_content_features(movies)
    )

    return ratings, movie_features, vectorizers, feature_matrix


def test_content_features_have_expected_shape(content_components):
    ratings, movies, vectorizers, feature_matrix = content_components

    assert feature_matrix.shape[0] == len(movies)
    assert feature_matrix.shape[1] > 0
    assert feature_matrix.nnz > 0
    assert vectorizers["titles"] is not None


def test_popularity_recommender_returns_ranked_movies(sample_data):
    ratings, movies = sample_data

    recommendations = build_popularity_recommender(
        ratings,
        minimum_ratings=1
    )

    assert not recommendations.empty
    assert {
        "movieId",
        "average_rating",
        "rating_count",
        "popularity_score"
    }.issubset(recommendations.columns)

    assert recommendations["popularity_score"].is_monotonic_decreasing


def test_popularity_recommender_respects_minimum_ratings(sample_data):
    ratings, movies = sample_data

    recommendations = build_popularity_recommender(
        ratings,
        minimum_ratings=3
    )

    assert (recommendations["rating_count"] >= 3).all()


def test_popularity_recommender_rejects_invalid_minimum(sample_data):
    ratings, movies = sample_data

    with pytest.raises(ValueError):
        build_popularity_recommender(
            ratings,
            minimum_ratings=0
        )


def test_content_recommender_returns_unrated_movies(content_components):
    ratings, movies, vectorizers, feature_matrix = content_components

    recommendations = recommend_content_based(
        user_id=1,
        ratings=ratings,
        movies=movies,
        feature_matrix=feature_matrix,
        top_n=5
    )

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == 1,
            "movieId"
        ]
    )

    assert "movieId" in recommendations.columns
    assert len(recommendations) <= 5
    assert not set(recommendations["movieId"]) & rated_ids


def test_content_recommender_returns_empty_for_unknown_user(
    content_components
):
    ratings, movies, vectorizers, feature_matrix = content_components

    recommendations = recommend_content_based(
        user_id=999,
        ratings=ratings,
        movies=movies,
        feature_matrix=feature_matrix
    )

    assert recommendations.empty


def test_collaborative_recommender_returns_unrated_movies(sample_data):
    ratings, movies = sample_data

    model = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    recommendations = model.recommend(
        user_id=1,
        top_n=5
    )

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == 1,
            "movieId"
        ]
    )

    assert "movieId" in recommendations.columns
    assert len(recommendations) <= 5
    assert not set(recommendations["movieId"]) & rated_ids


def test_collaborative_recommender_returns_empty_for_unknown_user(
    sample_data
):
    ratings, movies = sample_data

    model = ItemItemCollaborativeRecommender(ratings)

    assert model.recommend(user_id=999).empty


def test_collaborative_recommender_scores_are_bounded(sample_data):
    ratings, movies = sample_data

    model = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    recommendations = model.recommend(
        user_id=1,
        top_n=5
    )

    if not recommendations.empty:
        assert recommendations["score"].between(0.5, 5.0).all()


def test_hybrid_recommender_returns_expected_columns(content_components):
    ratings, movies, vectorizers, feature_matrix = content_components

    popularity = build_popularity_recommender(
        ratings,
        minimum_ratings=1
    )

    collaborative = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    recommendations = recommend_hybrid(
        user_id=1,
        ratings=ratings,
        movies=movies,
        feature_matrix=feature_matrix,
        popularity_rankings=popularity,
        collaborative_model=collaborative,
        top_n=5
    )

    expected_columns = {
        "movieId",
        "hybrid_score",
        "popularity_score",
        "content_score",
        "collaborative_score"
    }

    assert expected_columns.issubset(recommendations.columns)
    assert len(recommendations) <= 5


def test_hybrid_recommender_excludes_rated_movies(content_components):
    ratings, movies, vectorizers, feature_matrix = content_components

    popularity = build_popularity_recommender(
        ratings,
        minimum_ratings=1
    )

    collaborative = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    recommendations = recommend_hybrid(
        user_id=1,
        ratings=ratings,
        movies=movies,
        feature_matrix=feature_matrix,
        popularity_rankings=popularity,
        collaborative_model=collaborative,
        top_n=5
    )

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == 1,
            "movieId"
        ]
    )

    assert not set(recommendations["movieId"]) & rated_ids


def test_hybrid_recommender_rejects_invalid_weights(content_components):
    ratings, movies, vectorizers, feature_matrix = content_components

    popularity = build_popularity_recommender(
        ratings,
        minimum_ratings=1
    )

    collaborative = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    with pytest.raises(ValueError, match="Weights"):
        recommend_hybrid(
            user_id=1,
            ratings=ratings,
            movies=movies,
            feature_matrix=feature_matrix,
            popularity_rankings=popularity,
            collaborative_model=collaborative,
            weights={
                "popularity": 0.5,
                "content": 0.5
            }
        )


def test_hybrid_recommender_rejects_invalid_candidate_limit(
    content_components
):
    ratings, movies, vectorizers, feature_matrix = content_components

    popularity = build_popularity_recommender(
        ratings,
        minimum_ratings=1
    )

    collaborative = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    with pytest.raises(ValueError, match="candidate_limit"):
        recommend_hybrid(
            user_id=1,
            ratings=ratings,
            movies=movies,
            feature_matrix=feature_matrix,
            popularity_rankings=popularity,
            collaborative_model=collaborative,
            top_n=10,
            candidate_limit=5
        )


def test_recommenders_reject_invalid_top_n(sample_data):
    ratings, movies = sample_data

    model = ItemItemCollaborativeRecommender(
        ratings,
        minimum_common_users=1
    )

    with pytest.raises(ValueError):
        model.recommend(user_id=1, top_n=0)

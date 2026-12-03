
import pandas as pd
import pytest

from src.data import load_data as load_data_module
from src.data.preprocess import chronological_train_test_split


def test_load_data_reads_and_validates_files(tmp_path, monkeypatch):
    """Load valid ratings and movie metadata from a temporary directory."""

    ratings = pd.DataFrame({
        "userId": [1, 1, 2],
        "movieId": [10, 20, 10],
        "rating": [4.0, 3.5, 5.0],
        "timestamp": [100, 200, 150]
    })

    movies = pd.DataFrame({
        "movieId": [10, 20],
        "title": ["Movie A (2000)", "Movie B (2001)"],
        "genres": ["Drama", "Comedy"]
    })

    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    movies.to_csv(tmp_path / "movies.csv", index=False)

    monkeypatch.setattr(
        load_data_module,
        "DATASET_DIR",
        tmp_path
    )

    loaded_ratings, loaded_movies = load_data_module.load_data()

    assert len(loaded_ratings) == 3
    assert len(loaded_movies) == 2
    assert loaded_ratings["userId"].dtype.kind in "iu"
    assert loaded_ratings["movieId"].dtype.kind in "iu"
    assert loaded_ratings["rating"].dtype.kind == "f"


def test_load_data_raises_when_files_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        load_data_module,
        "DATASET_DIR",
        tmp_path
    )

    with pytest.raises(FileNotFoundError):
        load_data_module.load_data()


def test_load_data_rejects_invalid_rating_values(tmp_path, monkeypatch):
    ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [10],
        "rating": [6.0],
        "timestamp": [100]
    })

    movies = pd.DataFrame({
        "movieId": [10],
        "title": ["Movie A"],
        "genres": ["Drama"]
    })

    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    movies.to_csv(tmp_path / "movies.csv", index=False)

    monkeypatch.setattr(
        load_data_module,
        "DATASET_DIR",
        tmp_path
    )

    with pytest.raises(ValueError, match="outside the expected range"):
        load_data_module.load_data()


def test_load_data_rejects_duplicate_user_movie_ratings(
    tmp_path,
    monkeypatch
):
    ratings = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [10, 10],
        "rating": [4.0, 5.0],
        "timestamp": [100, 200]
    })

    movies = pd.DataFrame({
        "movieId": [10],
        "title": ["Movie A"],
        "genres": ["Drama"]
    })

    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    movies.to_csv(tmp_path / "movies.csv", index=False)

    monkeypatch.setattr(
        load_data_module,
        "DATASET_DIR",
        tmp_path
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_data_module.load_data()


def test_chronological_split_holds_out_latest_rating_per_user():
    ratings = pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 3],
        "movieId": [10, 20, 30, 40, 50, 60],
        "rating": [3.0, 4.0, 5.0, 3.5, 4.5, 4.0],
        "timestamp": [100, 200, 300, 100, 200, 150]
    })

    train, test = chronological_train_test_split(ratings)

    assert len(train) == 4
    assert len(test) == 2

    test_by_user = test.set_index("userId")

    assert test_by_user.loc[1, "movieId"] == 30
    assert test_by_user.loc[2, "movieId"] == 50

    assert 3 not in test["userId"].values


def test_chronological_split_has_no_user_movie_overlap():
    ratings = pd.DataFrame({
        "userId": [1, 1, 2, 2],
        "movieId": [10, 20, 30, 40],
        "rating": [3.0, 4.0, 3.5, 5.0],
        "timestamp": [100, 200, 100, 200]
    })

    train, test = chronological_train_test_split(ratings)

    train_pairs = set(
        zip(train["userId"], train["movieId"])
    )
    test_pairs = set(
        zip(test["userId"], test["movieId"])
    )

    assert train_pairs.isdisjoint(test_pairs)


def test_chronological_split_rejects_empty_data():
    ratings = pd.DataFrame(
        columns=["userId", "movieId", "rating", "timestamp"]
    )

    with pytest.raises(ValueError, match="empty"):
        chronological_train_test_split(ratings)


def test_chronological_split_rejects_missing_columns():
    ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [10]
    })

    with pytest.raises(ValueError, match="missing"):
        chronological_train_test_split(ratings)

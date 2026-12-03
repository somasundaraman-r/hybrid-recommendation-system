
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ml-latest-small"


def load_data():
    """Load and validate the MovieLens ratings and movie metadata."""

    ratings_path = DATASET_DIR / "ratings.csv"
    movies_path = DATASET_DIR / "movies.csv"

    if not ratings_path.exists() or not movies_path.exists():
        raise FileNotFoundError(
            "MovieLens files not found. Expected ratings.csv and movies.csv "
            f"inside: {DATASET_DIR}"
        )

    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    required_rating_columns = {
        "userId", "movieId", "rating", "timestamp"
    }
    required_movie_columns = {"movieId", "title", "genres"}

    if not required_rating_columns.issubset(ratings.columns):
        raise ValueError("Ratings dataset is missing required columns.")

    if not required_movie_columns.issubset(movies.columns):
        raise ValueError("Movies dataset is missing required columns.")

    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating", "timestamp"]
    ).copy()

    movies = movies.dropna(
        subset=["movieId", "title", "genres"]
    ).copy()

    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings["timestamp"] = ratings["timestamp"].astype(int)

    movies["movieId"] = movies["movieId"].astype(int)

    if not ratings["rating"].between(0.5, 5.0).all():
        raise ValueError("Ratings contain values outside the expected range.")

    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Duplicate user-movie ratings were found.")

    return ratings, movies

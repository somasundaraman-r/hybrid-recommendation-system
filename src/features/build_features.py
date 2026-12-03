
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_content_features(movies, tags=None):
    """
    Build TF-IDF content features from movie titles.

    Genre metadata is retained but excluded from the content
    similarity matrix because validation experiments showed
    that title-only features performed better.

    Tags are not used because their timestamps can introduce
    future-information leakage in this evaluation protocol.
    """

    required_columns = {"movieId", "title", "genres"}

    if not required_columns.issubset(movies.columns):
        raise ValueError("Movie metadata is missing required columns.")

    if movies.empty:
        raise ValueError("Movie metadata is empty.")

    movie_features = movies.copy()

    movie_features["title"] = (
        movie_features["title"].fillna("").astype(str)
    )

    movie_features["genres"] = (
        movie_features["genres"]
        .fillna("")
        .replace("(no genres listed)", "")
        .str.replace("|", " ", regex=False)
    )

    movie_features["title_text"] = (
        movie_features["title"]
        .str.replace(r"\(\d{4}\)", "", regex=True)
        .str.replace(r"[^a-zA-Z0-9 ]", " ", regex=True)
        .str.lower()
    )

    title_vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000
    )

    feature_matrix = title_vectorizer.fit_transform(
        movie_features["title_text"]
    )

    vectorizers = {
        "titles": title_vectorizer,
        "genres": None,
        "tags": None
    }

    return movie_features, vectorizers, feature_matrix

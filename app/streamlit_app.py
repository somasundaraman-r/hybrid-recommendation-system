
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# Ensure the project root is available for imports.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.data.load_data import load_data
from src.data.preprocess import chronological_train_test_split
from src.features.build_features import build_content_features

from src.recommenders.popularity import build_popularity_recommender
from src.recommenders.content_based import recommend_content_based
from src.recommenders.collaborative import (
    ItemItemCollaborativeRecommender
)
from src.recommenders.hybrid import recommend_hybrid


st.set_page_config(
    page_title="Hybrid Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


@st.cache_resource
def load_recommendation_system():
    """Load the dataset and build all recommendation components."""

    ratings, movies = load_data()

    train, test = chronological_train_test_split(ratings)

    movie_features, vectorizers, feature_matrix = (
        build_content_features(movies)
    )

    popularity = build_popularity_recommender(train)

    collaborative = ItemItemCollaborativeRecommender(train)

    return {
        "ratings": ratings,
        "movies": movie_features,
        "train": train,
        "test": test,
        "feature_matrix": feature_matrix,
        "popularity": popularity,
        "collaborative": collaborative
    }


def add_movie_details(recommendations, movies, score_column):
    """Attach movie titles and genres to recommendation results."""

    if recommendations.empty:
        return pd.DataFrame(
            columns=["title", "genres", "score"]
        )

    result = recommendations.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    result = result.rename(
        columns={score_column: "score"}
    )

    return result[
        ["title", "genres", "score"]
    ].reset_index(drop=True)


def main():
    st.title("Hybrid Movie Recommendation System")

    st.write(
        "Explore movie recommendations generated using popularity, "
        "content-based filtering, collaborative filtering, and a "
        "hybrid ranking approach."
    )

    try:
        with st.spinner("Loading recommendation models..."):
            system = load_recommendation_system()

    except FileNotFoundError as error:
        st.error(
            "MovieLens dataset not found. Download and extract the "
            "MovieLens Latest Small dataset into "
            "`data/raw/ml-latest-small/` before launching the app."
        )
        st.exception(error)
        return

    except Exception as error:
        st.error("The recommendation system could not be initialized.")
        st.exception(error)
        return

    ratings = system["ratings"]
    movies = system["movies"]
    train = system["train"]
    feature_matrix = system["feature_matrix"]
    popularity = system["popularity"]
    collaborative = system["collaborative"]

    st.sidebar.header("Recommendation settings")

    user_ids = sorted(ratings["userId"].unique().tolist())

    selected_user = st.sidebar.selectbox(
        "Select a MovieLens user",
        user_ids
    )

    top_n = st.sidebar.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10
    )

    user_ratings = ratings[
        ratings["userId"] == selected_user
    ].merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    st.subheader("Dataset overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Users", f"{ratings['userId'].nunique():,}")
    col2.metric("Movies", f"{len(movies):,}")
    col3.metric("Ratings", f"{len(ratings):,}")
    col4.metric("Selected user's ratings", f"{len(user_ratings):,}")

    st.divider()

    st.subheader(f"Rating history — User {selected_user}")

    if user_ratings.empty:
        st.info("No rating history is available for this user.")
    else:
        history = user_ratings[
            ["title", "genres", "rating"]
        ].sort_values(
            "rating",
            ascending=False
        )

        st.dataframe(
            history,
            width="stretch",
            hide_index=True
        )

    st.divider()

    st.subheader("Movie recommendations")

    try:
        with st.spinner("Generating recommendations..."):

            rated_ids = set(
                train.loc[
                    train["userId"] == selected_user,
                    "movieId"
                ]
            )

            popularity_results = (
                popularity[
                    ~popularity["movieId"].isin(rated_ids)
                ]
                .head(top_n)
                .rename(
                    columns={"popularity_score": "score"}
                )
            )

            content_results = recommend_content_based(
                user_id=selected_user,
                ratings=train,
                movies=movies,
                feature_matrix=feature_matrix,
                top_n=top_n
            )

            collaborative_results = collaborative.recommend(
                user_id=selected_user,
                top_n=top_n
            )

            hybrid_results = recommend_hybrid(
                user_id=selected_user,
                ratings=train,
                movies=movies,
                feature_matrix=feature_matrix,
                popularity_rankings=popularity,
                collaborative_model=collaborative,
                top_n=top_n
            )

        tabs = st.tabs([
            "Hybrid",
            "Popularity",
            "Content-based",
            "Collaborative"
        ])

        recommendation_sets = [
            (
                tabs[0],
                "Hybrid recommendations",
                hybrid_results,
                "hybrid_score"
            ),
            (
                tabs[1],
                "Popularity recommendations",
                popularity_results,
                "score"
            ),
            (
                tabs[2],
                "Content-based recommendations",
                content_results,
                "score"
            ),
            (
                tabs[3],
                "Collaborative recommendations",
                collaborative_results,
                "score"
            )
        ]

        for tab, heading, results, score_column in recommendation_sets:
            with tab:
                st.markdown(f"**{heading}**")

                if results.empty:
                    st.info(
                        "No recommendations are available for this user "
                        "from this method."
                    )
                    continue

                display_results = add_movie_details(
                    results,
                    movies,
                    score_column
                )

                st.dataframe(
                    display_results,
                    width="stretch",
                    hide_index=True
                )

    except Exception as error:
        st.error("An error occurred while generating recommendations.")
        st.exception(error)


if __name__ == "__main__":
    main()

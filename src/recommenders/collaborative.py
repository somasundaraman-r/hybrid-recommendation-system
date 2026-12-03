
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ItemItemCollaborativeRecommender:
    """Item-item collaborative filtering using centered ratings."""

    def __init__(self, ratings, minimum_common_users=2):
        required = {"userId", "movieId", "rating"}

        if not required.issubset(ratings.columns):
            raise ValueError("Ratings data is missing required columns.")

        if ratings.empty:
            raise ValueError("Ratings data is empty.")

        if minimum_common_users < 1:
            raise ValueError("minimum_common_users must be at least 1.")

        if ratings.duplicated(["userId", "movieId"]).any():
            raise ValueError("Duplicate user-movie ratings were found.")

        self.minimum_common_users = minimum_common_users
        self.regularization = 5.0

        self.user_ids = np.sort(ratings["userId"].unique())
        self.movie_ids = np.sort(ratings["movieId"].unique())

        self.user_to_index = {
            user_id: index
            for index, user_id in enumerate(self.user_ids)
        }

        self.movie_to_index = {
            movie_id: index
            for index, movie_id in enumerate(self.movie_ids)
        }

        user_indices = ratings["userId"].map(
            self.user_to_index
        ).to_numpy()

        movie_indices = ratings["movieId"].map(
            self.movie_to_index
        ).to_numpy()

        rating_values = ratings["rating"].to_numpy(dtype=float)

        self.rating_matrix = csr_matrix(
            (
                rating_values,
                (user_indices, movie_indices)
            ),
            shape=(len(self.user_ids), len(self.movie_ids))
        )

        rating_counts = np.diff(self.rating_matrix.indptr)

        self.user_means = np.asarray(
            self.rating_matrix.sum(axis=1)
        ).ravel() / np.maximum(rating_counts, 1)

        # Center ratings around each user's average.
        centered = self.rating_matrix.copy()

        centered.data -= np.repeat(
            self.user_means,
            rating_counts
        )

        centered.eliminate_zeros()

        # Calculate the number of users who rated each movie pair.
        binary_matrix = self.rating_matrix.copy()
        binary_matrix.data[:] = 1

        common_users = (
            binary_matrix.T @ binary_matrix
        ).tocsr()

        # Calculate sparse item-item cosine similarities.
        similarities = cosine_similarity(
            centered.T,
            dense_output=False
        ).tocsr()

        # Ignore movie pairs with insufficient common ratings.
        similarities = similarities.multiply(
            common_users >= minimum_common_users
        ).tocsr()

        similarities.setdiag(0)
        similarities.eliminate_zeros()

        self.item_similarity = similarities

    def recommend(self, user_id, top_n=10):
        """Recommend unrated movies using item-item similarities."""

        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        if user_id not in self.user_to_index:
            return pd.DataFrame(
                columns=["movieId", "score"]
            )

        user_index = self.user_to_index[user_id]

        user_ratings = self.rating_matrix.getrow(user_index)

        if user_ratings.nnz == 0:
            return pd.DataFrame(
                columns=["movieId", "score"]
            )

        rated_indices = user_ratings.indices
        rated_values = user_ratings.data

        # Similarities between all movies and this user's rated movies.
        similarities = self.item_similarity[:, rated_indices]

        # Use positive similarities for prediction.
        weights = similarities.maximum(0.0)

        # Calculate deviations from the user's average rating.
        deviations = (
            rated_values - self.user_means[user_index]
        )

        weighted_deviations = np.asarray(
            weights @ deviations
        ).ravel()

        denominator = np.asarray(
            weights.sum(axis=1)
        ).ravel()

        # Regularized prediction shrinks estimates toward the user mean.
        scores = self.user_means[user_index] + (
            weighted_deviations
            / (denominator + self.regularization)
        )

        scores = np.clip(scores, 0.5, 5.0)

        # Exclude movies without collaborative neighbours.
        candidate_mask = denominator > 0

        # Exclude movies already rated by this user.
        rated_mask = np.ones(
            len(self.movie_ids),
            dtype=bool
        )
        rated_mask[rated_indices] = False

        candidate_mask &= rated_mask

        recommendations = pd.DataFrame({
            "movieId": self.movie_ids[candidate_mask],
            "score": scores[candidate_mask]
        })

        return recommendations.sort_values(
            ["score", "movieId"],
            ascending=[False, True]
        ).head(top_n).reset_index(drop=True)

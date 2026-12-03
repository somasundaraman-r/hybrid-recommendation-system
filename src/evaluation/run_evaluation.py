
from pathlib import Path

import pandas as pd

from src.data.load_data import load_data
from src.data.preprocess import chronological_train_test_split
from src.features.build_features import build_content_features

from src.recommenders.popularity import build_popularity_recommender
from src.recommenders.content_based import recommend_content_based
from src.recommenders.collaborative import ItemItemCollaborativeRecommender
from src.recommenders.hybrid import recommend_hybrid

from src.evaluation.evaluate import (
    evaluate_recommender,
    summarize_evaluation
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MovieLens dataset...")
    ratings, movies = load_data()

    train, test = chronological_train_test_split(ratings)

    print(f"Training ratings: {len(train):,}")
    print(f"Testing ratings: {len(test):,}")

    print("\nBuilding content features...")
    movie_features, vectorizer, feature_matrix = (
        build_content_features(movies)
    )

    print("Building popularity recommender...")
    popularity = build_popularity_recommender(train)

    print("Building collaborative recommender...")
    collaborative = ItemItemCollaborativeRecommender(train)

    def popularity_recommender(user_id, top_n):
        rated_ids = set(
            train.loc[
                train["userId"] == user_id,
                "movieId"
            ]
        )

        return (
            popularity[
                ~popularity["movieId"].isin(rated_ids)
            ]
            .head(top_n)
            .rename(
                columns={"popularity_score": "score"}
            )
        )

    def content_recommender(user_id, top_n):
        return recommend_content_based(
            user_id=user_id,
            ratings=train,
            movies=movie_features,
            feature_matrix=feature_matrix,
            top_n=top_n
        )

    def collaborative_recommender(user_id, top_n):
        return collaborative.recommend(
            user_id=user_id,
            top_n=top_n
        )

    def hybrid_recommender(user_id, top_n):
        return recommend_hybrid(
            user_id=user_id,
            ratings=train,
            movies=movie_features,
            feature_matrix=feature_matrix,
            popularity_rankings=popularity,
            collaborative_model=collaborative,
            top_n=top_n
        )

    recommenders = {
        "Popularity": popularity_recommender,
        "Content-based": content_recommender,
        "Collaborative": collaborative_recommender,
        "Hybrid": hybrid_recommender
    }

    all_results = []
    summary_rows = []

    for name, recommender in recommenders.items():
        print(f"\nEvaluating {name}...")

        results = evaluate_recommender(
            recommender=recommender,
            test_ratings=test,
            k=10,
            relevance_threshold=4.0
        )

        if results.empty:
            print("No eligible users for evaluation.")
            continue

        results["recommender"] = name
        all_results.append(results)

        summary = summarize_evaluation(results)

        summary_rows.append({
            "recommender": name,
            "evaluated_users": len(results),
            "precision@10": summary.loc[
                "precision", "mean_score"
            ],
            "recall@10": summary.loc[
                "recall", "mean_score"
            ],
            "map@10": summary.loc[
                "map", "mean_score"
            ],
            "ndcg@10": summary.loc[
                "ndcg", "mean_score"
            ]
        })

    if not summary_rows:
        raise RuntimeError(
            "No recommender produced evaluation results."
        )

    summary_df = pd.DataFrame(summary_rows)

    detailed_df = pd.concat(
        all_results,
        ignore_index=True
    )

    summary_path = REPORT_DIR / "evaluation_summary.csv"
    detailed_path = REPORT_DIR / "evaluation_details.csv"

    summary_df.to_csv(summary_path, index=False)
    detailed_df.to_csv(detailed_path, index=False)

    print("\n" + "=" * 65)
    print("RECOMMENDATION EVALUATION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nReports saved:")
    print(summary_path)
    print(detailed_path)


if __name__ == "__main__":
    main()

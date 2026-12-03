# Hybrid Recommendation and Ranking System

A hybrid movie recommendation system that combines popularity-based ranking, content-based filtering, and item-item collaborative filtering to generate personalized movie recommendations.

The project includes an interactive Streamlit dashboard, ranking evaluation metrics, automated tests, and a reproducible evaluation workflow using the MovieLens Latest Small dataset.

## Features

- **Popularity-based recommendations:** Bayesian average rating to reduce the influence of movies with very few ratings.
- **Content-based filtering:** TF-IDF features extracted from movie titles and cosine similarity to identify similar movies.
- **Collaborative filtering:** Sparse item-item collaborative filtering using user-centered ratings, minimum co-rating thresholds, and regularization.
- **Hybrid ranking:** Combines popularity, content, and collaborative recommendation rankings using configurable weights.
- **Evaluation:** Precision@10, Recall@10, MAP@10, and NDCG@10.
- **Interactive dashboard:** Explore user rating histories and compare recommendations from all four approaches.
- **Automated tests:** Unit tests covering data processing, ranking metrics, and recommendation algorithms.

## Technology Stack

- Python 3.13
- Pandas and NumPy
- SciPy
- Scikit-learn
- Streamlit
- Pytest

## Dataset

This project uses the **MovieLens Latest Small** dataset provided by GroupLens Research.

Dataset source: https://grouplens.org/datasets/movielens/latest/

The dataset contains:

- 100,836 ratings
- 9,742 movies
- 610 users

The dataset is not included in this repository. Download the ZIP archive and extract it into `data/raw/`.

The resulting directory structure must be:

```text
data/
└── raw/
    └── ml-latest-small/
        ├── movies.csv
        ├── ratings.csv
        ├── links.csv
        ├── tags.csv
        └── README.txt
```

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd hybrid-recommendation-system
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Download the dataset

Download the MovieLens Latest Small ZIP archive:

https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Extract the archive into `data/raw/`.

Make sure that `ratings.csv` and `movies.csv` are located inside:

`data/raw/ml-latest-small/`

## Run the Application

Start the Streamlit dashboard from the project root:

```bash
streamlit run app/streamlit_app.py
```

The dashboard allows users to:

- Select a user from the dataset.
- Inspect their rating history.
- Generate hybrid recommendations.
- Compare popularity, content-based, and collaborative recommendations.
- View recommended movie titles, genres, and ranking scores.

## Run the Evaluation

Execute the evaluation pipeline:

```bash
python -m src.evaluation.run_evaluation
```

The pipeline:

1. Loads and validates the dataset.
2. Creates a per-user chronological training and test split.
3. Builds content features and recommendation models.
4. Evaluates all four recommendation approaches using the same eligible users.
5. Saves the evaluation summary and detailed results under `reports/`.

## Evaluation Methodology

### Data splitting

The evaluation uses a per-user chronological holdout:

- Each user with at least two ratings has their latest rating held out for testing.
- Users with only one rating remain in the training data.
- Training data contains 100,226 ratings.
- Test data contains 610 ratings.

This is a per-user holdout rather than a single global time-based split. Consequently, it should not be interpreted as a strict simulation of recommendations made at one historical point in time.

### Relevance criteria

A held-out rating of 4.0 or higher is considered relevant.

- Users with relevant held-out ratings: 363
- Users excluded because their held-out rating is below the relevance threshold: 247

All four recommendation approaches are evaluated on the same 363 eligible users.

### Ranking metrics

| Metric | Description |
|---|---|
| Precision@10 | Proportion of the top 10 recommendation positions that are relevant |
| Recall@10 | Proportion of relevant held-out items retrieved in the top 10 |
| MAP@10 | Mean average precision at 10 |
| NDCG@10 | Normalized discounted cumulative gain at 10 |

Each eligible user has one held-out rating in this evaluation. Therefore, each user has at most one relevant test item. Results should be interpreted in the context of this relatively small and limited evaluation setup.

## Test Results

Final held-out test-set results:

| Recommender | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0052 | 0.0523 | 0.0213 | 0.0285 |
| Content-based | 0.0017 | 0.0165 | 0.0105 | 0.0119 |
| Collaborative | 0.0050 | 0.0496 | 0.0223 | 0.0285 |
| **Hybrid** | **0.0066** | **0.0661** | **0.0259** | **0.0352** |

The hybrid approach achieved the strongest results across all four reported ranking metrics on this held-out test set.

These results demonstrate comparative performance on this dataset and evaluation protocol. They do not establish performance on other datasets or production recommendation traffic.

## Run the Tests

Run the automated test suite:

```bash
python -m pytest -v
```

The tests cover:

- Dataset loading and validation
- Chronological train-test splitting
- Ranking metric calculations
- Duplicate recommendation handling
- Popularity ranking
- Content-based recommendations
- Collaborative filtering
- Hybrid recommendation ranking
- Invalid input and parameter handling

## Project Structure

```text
hybrid-recommendation-system/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   │
│   ├── features/
│   │   └── build_features.py
│   │
│   ├── recommenders/
│   │   ├── popularity.py
│   │   ├── content_based.py
│   │   ├── collaborative.py
│   │   └── hybrid.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       ├── evaluate.py
│       └── run_evaluation.py
│
├── tests/
│   ├── test_data.py
│   ├── test_metrics.py
│   └── test_recommenders.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Limitations

- The dataset is relatively small compared with production recommendation datasets.
- The evaluation uses one held-out rating per eligible user.
- The per-user split is not globally time-consistent.
- Content-based features use movie titles rather than a richer combination of metadata.
- Results may differ with other datasets, relevance thresholds, and evaluation protocols.

## Reproducibility

The dataset must be downloaded separately. Model components and evaluation reports are generated locally by running the project commands.

The application and evaluation pipeline are designed to run from the repository root after installing dependencies and placing the dataset in the expected directory.

## License and Dataset Attribution

MovieLens data is provided by GroupLens Research.

Dataset information and usage terms: https://grouplens.org/datasets/movielens/
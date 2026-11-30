from pathlib import Path

import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
CLUSTERING_INPUTS_DIR = ROOT / "data" / "processed" / "clustering_inputs"
CLUSTERING_RESULTS_DIR = ROOT / "data" / "processed" / "clustering_results"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def unit_length(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def load_recommender_data(
    inputs_dir: Path = CLUSTERING_INPUTS_DIR,
    results_dir: Path = CLUSTERING_RESULTS_DIR,
) -> tuple[pl.DataFrame, np.ndarray]:
    books = pl.read_parquet(inputs_dir / "books.parquet")
    embeddings = np.load(inputs_dir / "embeddings_full.npy").astype(np.float32)
    norm_embeddings = unit_length(embeddings)

    # Optionally attach cluster labels if clustering.ipynb outputs are present
    if results_dir.exists():
        for candidate in sorted(results_dir.glob("*.parquet")):
            cluster_df = pl.read_parquet(candidate)
            if "book_id" in cluster_df.columns:
                cluster_cols = [
                    c for c in cluster_df.columns
                    if c != "book_id" and c not in books.columns
                ]
                if cluster_cols:
                    books = books.join(
                        cluster_df.select(["book_id", *cluster_cols]),
                        on="book_id",
                        how="left",
                    )
                    break

    return books, norm_embeddings


def recommend_by_book(
    book_id: str,
    books: pl.DataFrame,
    norm_embeddings: np.ndarray,
    top_k: int = 5,
    penalty_weight: float = 0.015,
    rating_weight: float = 0.0,
) -> pl.DataFrame:
    book_ids = books["book_id"].to_list()
    if book_id not in book_ids:
        raise ValueError(f"book_id '{book_id}' not found in books.parquet.")

    seed_idx = book_ids.index(book_id)
    base_sim = norm_embeddings @ norm_embeddings[seed_idx]

    ratings_count = (
        books["ratings_count"].fill_null(0).to_numpy().astype(np.float64)
        if "ratings_count" in books.columns
        else np.zeros(len(books), dtype=np.float64)
    )
    avg_rating = (
        books["average_rating"].fill_null(0.0).to_numpy().astype(np.float64)
        if "average_rating" in books.columns
        else np.zeros(len(books), dtype=np.float64)
    )

    score = (
        base_sim
        - penalty_weight * np.log10(1.0 + np.maximum(ratings_count, 0.0))
        + rating_weight * (avg_rating / 5.0)
    )
    score[seed_idx] = -np.inf

    top_indices = np.argsort(score)[::-1][:top_k]
    rows = []
    for idx in top_indices:
        i = int(idx)
        row = {
            "book_id": str(books["book_id"][i]),
            "title": str(books["title"][i]),
            "similarity": round(float(base_sim[i]), 4),
            "score": round(float(score[i]), 4),
            "ratings_count": int(ratings_count[i]),
            "average_rating": round(float(avg_rating[i]), 2),
        }
        if "edition_book_id" in books.columns:
            row["edition_book_id"] = str(books["edition_book_id"][i])
        if "genre_label" in books.columns:
            row["genre_label"] = str(books["genre_label"][i])
        rows.append(row)

    return pl.DataFrame(rows)


def search_by_prompt(
    prompt: str,
    books: pl.DataFrame,
    norm_embeddings: np.ndarray,
    model: SentenceTransformer | None = None,
    top_k: int = 5,
    penalty_weight: float = 0.0,
) -> pl.DataFrame:
    if model is None:
        model = SentenceTransformer(EMBED_MODEL)

    query_vec = model.encode(prompt, normalize_embeddings=True).astype(np.float32)
    base_sim = norm_embeddings @ query_vec

    ratings_count = (
        books["ratings_count"].fill_null(0).to_numpy().astype(np.float64)
        if "ratings_count" in books.columns
        else np.zeros(len(books), dtype=np.float64)
    )
    score = base_sim - penalty_weight * np.log10(1.0 + np.maximum(ratings_count, 0.0))

    top_indices = np.argsort(score)[::-1][:top_k]
    rows = []
    for idx in top_indices:
        i = int(idx)
        row = {
            "book_id": str(books["book_id"][i]),
            "title": str(books["title"][i]),
            "similarity": round(float(base_sim[i]), 4),
            "score": round(float(score[i]), 4),
            "ratings_count": int(ratings_count[i]),
        }
        if "edition_book_id" in books.columns:
            row["edition_book_id"] = str(books["edition_book_id"][i])
        if "genre_label" in books.columns:
            row["genre_label"] = str(books["genre_label"][i])
        rows.append(row)

    return pl.DataFrame(rows)
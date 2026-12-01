
from pathlib import Path
import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "semantic_search"

books = pl.read_parquet(DATA_DIR / "search_books.parquet")
embeddings = np.load(DATA_DIR / "description_embeddings.npy")

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

query = "A psychological thriller about a woman hiding a dark secret"

# BGE's recommended instruction for short-to-long retrieval
instruction = "Represent this sentence for searching relevant passages: "
query_embedding = model.encode(
    instruction + query,
    normalize_embeddings=True
)

# Cosine similarity because vectors are normalized
scores = embeddings @ query_embedding

top_indices = np.argsort(scores)[::-1][:5]

print("\nTOP 5 SEMANTIC SEARCH RESULTS\n")

for idx in top_indices:
    book = books.row(int(idx), named=True)
    print(f"Title: {book['title']}")
    print(f"Similarity: {scores[idx]:.4f}")
    print("-" * 40)

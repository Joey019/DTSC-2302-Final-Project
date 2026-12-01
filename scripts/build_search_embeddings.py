
from pathlib import Path
import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "semantic_search"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 16
CHUNK_SIZE = 1000

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading cleaned books...")
    books = pl.read_parquet(DATA_DIR / "cleaned_books.parquet")
    books = books.filter(
        pl.col("description").is_not_null()
        & (pl.col("description").str.len_chars() >= 100)
    )

    print(f"Found {len(books):,} searchable books")

    print("[2/3] Loading BGE embedding model...")
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 512

    descriptions = books["description"].to_list()

    
    print("[3/3] Generating book embeddings...")

    import hashlib
    import json

    chunk_dir = OUTPUT_DIR / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Check that saved chunks belong to this exact dataset and model.
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "model": MODEL_NAME,
                "max_tokens": model.max_seq_length,
                "descriptions": descriptions,
            },
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    fingerprint_file = chunk_dir / "fingerprint.txt"

    if fingerprint_file.exists():
        if fingerprint_file.read_text() != fingerprint:
            raise RuntimeError(
                "Existing checkpoints belong to a different dataset. "
                "Remove the semantic_search/chunks folder before restarting."
            )
    elif any(chunk_dir.glob("chunk_*.npy")):
        raise RuntimeError(
            "Found checkpoints without a fingerprint. "
            "Remove the semantic_search/chunks folder before restarting."
        )
    else:
        fingerprint_file.write_text(fingerprint)

    chunks = []

    for start in range(0, len(descriptions), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(descriptions))
        chunk_number = start // CHUNK_SIZE
        chunk_file = chunk_dir / f"chunk_{chunk_number:04d}.npy"

        if chunk_file.exists():
            print(f"Loading completed chunk {chunk_number + 1}")
            vectors = np.load(chunk_file)
            if vectors.shape != (end - start, 384):
                raise RuntimeError(f"Invalid checkpoint: {chunk_file}")
        else:
            print(f"Processing books {start + 1:,} to {end:,}")

            vectors = model.encode(
                descriptions[start:end],
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)

            # Save atomically to avoid reusing incomplete checkpoint files.
            temporary_file = chunk_file.with_suffix(".tmp")
            with temporary_file.open("wb") as file:
                np.save(file, vectors)
            temporary_file.replace(chunk_file)

        chunks.append(vectors)

    embeddings = np.vstack(chunks)
    np.save(OUTPUT_DIR / "description_embeddings.npy", embeddings)
    books.write_parquet(OUTPUT_DIR / "search_books.parquet")

    print("Semantic search embeddings generated successfully!")
    print(f"Embedding shape: {embeddings.shape}")

if __name__ == "__main__":
    main()

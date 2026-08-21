"""
build_index.py — Build a FAISS index from Day 9 embeddings and confirm
you can query it and get back correctly ranked nearest chunks.
"""

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

EMBEDDINGS_PATH = "embeddings.npy"        # from Day 9 embed.py
CHUNKS_PATH = "chunk_metadata.json"       # parallel chunk texts/metadata
INDEX_SAVE_PATH = "faiss_index.bin"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # same one used on Day 9


def load_data():
    embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return embeddings, chunks


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    # Normalize vectors so inner product == cosine similarity
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine sim
    index.add(embeddings)
    return index


def query_index(query: str, index: faiss.Index, chunks: list, model, top_k: int = 3):
    query_vec = model.encode([query]).astype("float32")
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, top_k)

    print(f"\nQuery: {query}")
    print(f"Top {top_k} nearest chunks:\n")
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        chunk_text = chunks[idx]["text"] if isinstance(chunks[idx], dict) else chunks[idx]
        preview = chunk_text[:200].replace("\n", " ")
        print(f"  Rank {rank} (score: {score:.4f}): {preview}...\n")


if __name__ == "__main__":
    print("Loading embeddings and chunks...")
    embeddings, chunks = load_data()
    print(f"Loaded {embeddings.shape[0]} embeddings of dim {embeddings.shape[1]}")

    print("Building FAISS index...")
    index = build_faiss_index(embeddings)

    print(f"Saving index to {INDEX_SAVE_PATH}...")
    faiss.write_index(index, INDEX_SAVE_PATH)

    print("Loading embedding model for query...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    sample_query = "What is the attention mechanism in transformers?"
    query_index(sample_query, index, chunks, model, top_k=3)
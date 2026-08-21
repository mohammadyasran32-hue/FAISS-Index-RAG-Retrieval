from sentence_transformers import SentenceTransformer
import json
import numpy as np
from ingest import ingest_documents
from chunking import chunk_documents

# Step 1: Load and chunk documents
documents = ingest_documents("sample_docs/")
chunks = chunk_documents(documents)  # list of {filename, chunk_id, text} dicts

# Step 2: Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Step 3: Generate embeddings for every chunk's text
texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts, show_progress_bar=True)

# Step 4: Save embeddings as .npy
np.save("embeddings.npy", embeddings)

# Step 5: Save parallel metadata (filename, chunk_id, text) as .json
with open("chunk_metadata.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2)

print(f"Generated {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
print("Saved embeddings.npy and chunk_metadata.json")
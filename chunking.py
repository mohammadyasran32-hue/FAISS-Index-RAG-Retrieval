from ingest import ingest_documents

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into chunks of chunk_size characters,
    with overlap characters shared between consecutive chunks.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # move forward, but overlap a bit

    return chunks

def chunk_documents(documents, chunk_size=500, overlap=50):
    """
    Takes a list of {filename, text} dicts, returns a list of
    {filename, chunk_id, text} dicts for every chunk.
    """
    all_chunks = []
    for doc in documents:
        doc_chunks = chunk_text(doc["text"], chunk_size, overlap)
        for i, chunk in enumerate(doc_chunks):
            all_chunks.append({
                "filename": doc["filename"],
                "chunk_id": i,
                "text": chunk
            })
    return all_chunks

if __name__ == "__main__":
    docs = ingest_documents("sample_docs")
    chunks = chunk_documents(docs)

    total_chunks = len(chunks)
    avg_length = sum(len(c["text"]) for c in chunks) / total_chunks

    print(f"\nTotal chunks: {total_chunks}")
    print(f"Average chunk length: {avg_length:.1f} characters")

    # Optional: show a sample chunk
    print("\n--- Sample chunk ---")
    print(chunks[0]["text"][:200], "...")
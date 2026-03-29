import faiss
import numpy as np
import os
import pickle

# Folder to store FAISS data
FAISS_DIR = "vector_store_faiss"
os.makedirs(FAISS_DIR, exist_ok=True)

INDEX_FILE = os.path.join(FAISS_DIR, "faiss_index.index")
METADATA_FILE = os.path.join(FAISS_DIR, "metadata.pkl")

DIMENSION = 3072  # should match your embedding dimension
METRIC = faiss.METRIC_INNER_PRODUCT  # for cosine (if normalized)

# Initialize or load FAISS index
if os.path.exists(INDEX_FILE):
    index = faiss.read_index(INDEX_FILE)
    with open(METADATA_FILE, "rb") as f:
        metadata_store = pickle.load(f)
else:
    index = faiss.IndexFlatIP(DIMENSION)  # Flat index with inner product (cosine with normalization)
    metadata_store = []

def upsert_chunks(doc_id, chunks, embeddings):
    global index, metadata_store

    embeddings = np.array(embeddings).astype('float32')
    faiss.normalize_L2(embeddings)  # Normalize for cosine similarity

    index.add(embeddings)
    metadata_store.extend([
        {"id": f"{doc_id}_{i}", "text": chunk}
        for i, chunk in enumerate(chunks)
    ])
    _save_index()

def query_similar(text_embedding, top_k=5):
    embedding = np.array([text_embedding]).astype('float32')
    faiss.normalize_L2(embedding)

    distances, indices = index.search(embedding, top_k)
    results = []
    for idx, score in zip(indices[0], distances[0]):
        if idx < len(metadata_store):
            result = metadata_store[idx].copy()
            result["score"] = float(score)
            results.append(result)
    chunks = [m["text"] for m in results]
    return chunks

def _save_index():
    faiss.write_index(index, INDEX_FILE)
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(metadata_store, f)
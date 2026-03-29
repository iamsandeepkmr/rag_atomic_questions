from pinecone import Pinecone, ServerlessSpec
from app.config import PINECONE_API_KEY, PINECONE_INDEX_NAME

pc = Pinecone(api_key=PINECONE_API_KEY)
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=3072,
            metric='cosine',
            spec=ServerlessSpec(
                cloud='aws',
                region='us-east-1'
            )
        )

index = pc.Index(PINECONE_INDEX_NAME)

def upsert_chunks(doc_id, chunks, embeddings):
    vectors = [(f"{doc_id}_{i}", emb, {"text": chunk}) for i, (chunk, emb) in enumerate(zip(chunks, embeddings))]
    index.upsert(vectors)

def query_similar(text_embedding, top_k=5):
    results = index.query(vector=text_embedding, top_k=top_k, include_metadata=True)["matches"]
    chunks = [m["metadata"]["text"] for m in results]
    return chunks

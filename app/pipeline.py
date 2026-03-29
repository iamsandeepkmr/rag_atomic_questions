from app.chunker import chunk_text
from app.vector_store_pinecone import upsert_chunks
# from app.vector_store_faiss import upsert_chunks
from app.question_splitter import generate_atomic_questions
from app.retriever import retrieve_contexts
from app.answer_generator import generate_answer
from llm.zookeeper_api_client import embed_documents

def upload_document(doc_id, text):
    chunks = chunk_text(text)
    embeddings = embed_documents(chunks)
    upsert_chunks(doc_id, chunks, embeddings)
    return len(chunks)

def ask(prompt):
    atomic = generate_atomic_questions(prompt)
    context = retrieve_contexts(atomic)
    return generate_answer(prompt, context)

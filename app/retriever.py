from app.vector_store_pinecone import query_similar
# from app.vector_store_faiss import query_similar
from llm.zookeeper_api_client import embed_documents, get_response
import re

# def retrieve_contexts(atomic_questions, top_k=3): # This function retrieves contexts for atomic questions
#     contexts = []
#     for q in atomic_questions:
#         embedding = embed_documents([q])[0]
#         results = query_similar(embedding, top_k=top_k)
#         contexts.extend([m["metadata"]["text"] for m in results])
#     return list(set(contexts))


def retrieve_contexts(atomic_questions, top_k=3, initial_k=15): # This function retrieves contexts for atomic questions and reranks them
    contexts = []
    for q in atomic_questions:
        embedding = embed_documents([q])[0]
        chunks = query_similar(embedding, initial_k) # Initial query to get more results
        # chunks = [m["metadata"]["text"] for m in results]
        top_chunks = rerank_chunks(chunks, q, top_k)  # Rerank the chunks using LLM based on the question and return top_k
        contexts.extend(top_chunks)
    return list(set(contexts))


def extract_ids_from_response(response_text: str) -> list[int]:
    return [int(i) for i in re.findall(r"\d+", response_text)]


def rerank_chunks(chunks: list[str], question: str, top_k: int = 3) -> list[str]:
    formatted_chunks = "\n\n".join(
        [f"[{i+1}] {chunk}" for i, chunk in enumerate(chunks)]
    ) # Assigning indices to chunks for easier reference

    messages = [
        {
            "role": "system",
            "content": "You are an AI assistant that ranks passages based on their relevance to a question.",
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Passages:\n{formatted_chunks}\n\n"
                "Rank the passages above by their relevance to the question. "
                "Return a list of passage numbers in descending order of relevance."
            ),
        },
    ]

    response = get_response(messages) # Get the response from the LLM
    ranked_ids = extract_ids_from_response(response) # Extract the passage indices from the response

    return [chunks[i - 1] for i in ranked_ids[:top_k] if 1 <= i <= len(chunks)] # Return the top_k chunks based on the ranked indices

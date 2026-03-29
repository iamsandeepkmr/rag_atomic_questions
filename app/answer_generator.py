from llm.zookeeper_api_client import get_response

def generate_answer(question, context_chunks):
    context = "\n\n".join(context_chunks)

    system_prompt = {
        "role": "system",
        "content": (
            "You are a helpful AI assistant. Use only the provided context to answer the question."
            "If the answer is not contained in the context, respond with 'I don't know.'"
    )
    }

    user_prompt = {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    }

    messages=[system_prompt, user_prompt]

    response = get_response(messages)

    return response.strip()

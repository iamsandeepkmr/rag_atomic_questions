from llm.zookeeper_api_client import get_response

def generate_atomic_questions(prompt): 
    system_prompt = {
        "role": "system",
        "content": (
        "You are an expert question decomposer. Break the user query into atomic sub-questions. "
        "Each sub-question should be clear and answerable individually. Do not answer the questions."
        )
    }

    user_prompt = {
        "role": "user",
        "content": f"Break down this question:\n{prompt}\n\nReturn only the sub-questions."
    }

    messages = [system_prompt, user_prompt]
    response = get_response(messages)
    return [line.split(". ", 1)[1] if ". " in line else line for line in response.strip().splitlines()]

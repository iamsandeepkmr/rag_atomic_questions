from typing import List
import requests
from app.config  import ZOOKEEPER_API_KEY, GENERATE_URL, GENERATIVE_MODEL, EMBEDDINGS_MODEL, EMBEDDINGS_URL

def get_response(messages: List[dict]) -> str:
        payload = {
            "model": GENERATIVE_MODEL,
            "messages": messages,
            "stream": False,
            "temperature": 0
        }

        api_key = ZOOKEEPER_API_KEY
        headers = {
            "api-key": api_key, 
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(GENERATE_URL, json=payload, headers=headers, timeout=180)
            response.raise_for_status()
            response_dict = response.json()
            return response_dict['choices'][0]['message']['content']
        except requests.exceptions.RequestException as e:
            print(f"Generation request failed: {e}")
            return "ERROR: Failed to get response."


def embed_documents(messages: List[str]) -> List[List[float]]:
    payload = {
        "model": EMBEDDINGS_MODEL,
        "input": messages,
    }
    api_key = ZOOKEEPER_API_KEY
    headers = {
        "Content-Type": "application/json",
        "api-key": api_key
    }

    try:
        response = requests.post(EMBEDDINGS_URL, json=payload, headers=headers, timeout=90)
        response.raise_for_status()
        response_dict = response.json()
        embeddings = [item["embedding"] for item in response_dict["data"]]
        return embeddings
    except requests.exceptions.RequestException as e:
        print(f"Embedding request failed: {e}")
        return []  # Or raise exception based on your need

    
def embed_query(message: str) -> List[float]:
    embeddings = embed_documents([message])
    return embeddings[0] if embeddings else []
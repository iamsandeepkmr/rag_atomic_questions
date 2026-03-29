import os

ZOOKEEPER_API_KEY = os.getenv("ZOOKEEPER_API_KEY", "expedited-tomato-shipment-foundry")
EMBEDDINGS_URL = os.getenv("EMBEDDINGS_URL", "https://llm.reasoning.innovation.kognitwin.com/proxy/embeddings")
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-large")
GENERATE_URL = os.getenv("GENERATE_URL", "https://llm.reasoning.innovation.kognitwin.com/proxy/chat/completions")
GENERATIVE_MODEL = os.getenv("GENERATIVE_MODEL", "gpt-4o")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")


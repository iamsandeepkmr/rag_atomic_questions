from nltk.tokenize import sent_tokenize
import nltk
nltk.download("punkt")

def chunk_text(text, max_tokens=300): # Sentence-based chunking with a max token limit (greedy sentence grouping up to a token threshold)
    sentences = sent_tokenize(text)
    chunks, current, length = [], [], 0
    for s in sentences:
        tokens = len(s.split())
        if length + tokens > max_tokens:
            chunks.append(" ".join(current))
            current, length = [], 0
        current.append(s)
        length += tokens
    if current:
        chunks.append(" ".join(current))
    return chunks

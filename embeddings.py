import os
import time
import numpy as np
from dotenv import load_dotenv
from google import genai

from chunking import load_and_chunk

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-embedding-2"
PDF_PATH = "data/Lecture 3(embedded).pdf"   
NUM_CHUNKS = 20                             


def embed_text(text):
    """Turn one string into a vector (one call, one string)."""
    result = client.models.embed_content(model=MODEL, contents=text)
    return result.embeddings[0].values


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    chunks = load_and_chunk(PDF_PATH)[:NUM_CHUNKS]
    print(f"Embedding {len(chunks)} chunks...")

    vectors = []
    for chunk in chunks:
        vectors.append(embed_text(chunk["text"]))
        time.sleep(0.5)  
    vectors = np.array(vectors)
    print("Vectors shape:", vectors.shape)  

    question = input("\nAsk something: ")
    q_vector = np.array(embed_text(question))

    scores = [cosine_similarity(q_vector, v) for v in vectors]

    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
    for i in top:
        print(f"\n--- score {scores[i]:.3f} | page {chunks[i]['page']} ---")
        print(chunks[i]["text"])


if __name__ == "__main__":
    main()
def embed_query(question):
    return embed_text(f"task: search result | query: {question}")


def embed_document(text, title="none"):
    return embed_text(f"title: {title} | text: {text}")
import time
import chromadb

from chunking import load_and_chunk
from embeddings import embed_query, embed_document

PDF_PATH = "data/Lecture 3(embedded).pdf"   # change to your actual filename
DB_PATH = "chroma_db"
COLLECTION_NAME = "notes"

db = chromadb.PersistentClient(path=DB_PATH)
collection = db.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},  # distance = 1 - cosine similarity
)


def index_pdf(pdf_path):
    """Embed every chunk once and store it. Skips if already indexed."""
    if collection.count() > 0:
        print(f"Already indexed ({collection.count()} chunks), skipping.")
        return

    chunks = load_and_chunk(pdf_path)
    print(f"Embedding {len(chunks)} chunks (this runs only once)...")

    ids, documents, embeddings, metadatas = [], [], [], []
    for i, chunk in enumerate(chunks):
        ids.append(f"chunk_{i}")
        documents.append(chunk["text"])
        embeddings.append(embed_document(chunk["text"]))
        metadatas.append({"page": chunk["page"]})
        time.sleep(0.5)  # avoid rate-limit (429) errors

        if (i + 1) % 10 == 0:
            print(f"  embedded {i + 1}/{len(chunks)}")

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Stored {collection.count()} chunks in '{DB_PATH}/'.")


def search(question, n_results=3):
    """Return the top chunks for a question as a list of dictionaries."""
    q_vector = embed_query(question)
    results = collection.query(
        query_embeddings=[q_vector],
        n_results=n_results,
    )

    # results are lists of lists (one inner list per query), so take [0]
    hits = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"text": text, "page": meta["page"], "distance": dist})
    return hits


def main():
    index_pdf(PDF_PATH)

    question = input("\nAsk something: ")
    for hit in search(question):
        print(f"\n--- distance {hit['distance']:.3f} | page {hit['page']} ---")
        print(hit["text"])


if __name__ == "__main__":
    main()
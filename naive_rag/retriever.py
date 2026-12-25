"""
STEP 3: RETRIEVER = find the chunks that match a question.

1. Turn every chunk into numbers (an "embedding") and save them in Chroma.
   This happens only the first time.
2. Turn the question into numbers too, and find the closest chunks.

Run it and ask questions:
    python retriever.py
"""
from pathlib import Path

import chromadb                                        # the vector database
from sentence_transformers import SentenceTransformer  # makes the embeddings

from chunking import chunk_documents
from ingestion import load_documents

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # free, runs on your laptop
DB_FOLDER = Path(__file__).parent / "chroma_db"
TOP_K = 3                               # how many chunks to bring back

model = SentenceTransformer(MODEL_NAME)
database = chromadb.PersistentClient(path=str(DB_FOLDER))
collection = database.get_or_create_collection("naive_rag", configuration={"hnsw": {"space": "cosine"}})


def build_index():
    """Read -> chunk -> embed -> save. Only needed once."""
    chunks = chunk_documents(load_documents())
    texts = [chunk["text"] for chunk in chunks]

    print(f"Making embeddings for {len(chunks)} chunks...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"source": chunk["source"], "page": chunk["page"]} for chunk in chunks],
    )
    print("Saved in", DB_FOLDER)


def search(question, top_k=TOP_K):
    """Find the top_k chunks closest in meaning to the question."""
    question_embedding = model.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[question_embedding], n_results=top_k)

    found = []
    for text, info, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        found.append({
            "text": text,
            "source": info["source"],
            "page": info["page"],
            "score": round(1 - distance, 3),           # 1 = same meaning, 0 = unrelated
        })
    return found


if __name__ == "__main__":
    if collection.count() == 0:                        # first time: build the database
        build_index()

    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if not question:
            break
        for number, chunk in enumerate(search(question), start=1):
            print(f"\n[{number}] {chunk['source']}, page {chunk['page']}  (score {chunk['score']})")
            print(chunk["text"][:300], "...")

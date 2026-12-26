"""
The VECTOR DATABASE (shared by all 3 RAG methods).

- One embedding model turns text into numbers ("embeddings").
- Chroma saves the chunks and their embeddings in the folder chroma_db/.
- Each method has its own collection (= its own table of chunks).

The embeddings are made only the first time. Delete chroma_db/ to make them again.
"""
from pathlib import Path

import chromadb                                        # the vector database
from sentence_transformers import SentenceTransformer  # makes the embeddings

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"   # free, runs on your laptop
DB_FOLDER = Path(__file__).parent / "chroma_db"

model = SentenceTransformer(EMBEDDING_MODEL)
database = chromadb.PersistentClient(path=str(DB_FOLDER))


def get_collection(name, make_chunks):
    """Open a collection. If it is empty, make the chunks, embed them and save them.

    make_chunks is a function that returns the list of chunks.
    It is only called the first time, because chunking needs all the documents.
    """
    collection = database.get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    if collection.count() == 0:
        chunks = make_chunks()
        texts = [chunk["text"] for chunk in chunks]
        print(f"Making embeddings for {len(chunks)} chunks ({name})...")
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[{"source": chunk["source"], "page": chunk["page"]} for chunk in chunks],
        )
    return collection


def all_chunks(collection):
    """Every chunk of a collection, as {id: {"id", "text", "source", "page"}}."""
    everything = collection.get()
    return {
        chunk_id: {"id": chunk_id, "text": text, "source": info["source"], "page": info["page"]}
        for chunk_id, text, info in zip(everything["ids"], everything["documents"], everything["metadatas"])
    }


def search_by_meaning(collection, question, top_k):
    """The top_k chunks closest in meaning to the question: [(chunk id, similarity 0-1)], best first."""
    question_embedding = model.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[question_embedding], n_results=top_k)
    return [(chunk_id, 1 - distance) for chunk_id, distance in zip(results["ids"][0], results["distances"][0])]

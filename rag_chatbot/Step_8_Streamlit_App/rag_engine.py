"""
RAG ENGINE (retrieve + generate) used by the Streamlit app
----------------------------------------------------------
Same logic as Step 5 (retriever) and Step 6 (generator), in one file:
1. retrieve(question)  -> the best chunks from ChromaDB
2. generate(question)  -> Gemini writes an answer with [Source N] citations
3. find_citations()    -> which [Source N] the answer actually used

When you finish Step 7 (new database / better retriever), only change
the SETTINGS block below. The app and the evaluation keep working.
"""
import os
import re
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                  # Step_8_Streamlit_App
RAG_FOLDER = THIS_FOLDER.parent                      # rag_chatbot
PROJECT_FOLDER = RAG_FOLDER.parent                   # Tech_Nova_Solutions (where .env is)

DB_FOLDER = RAG_FOLDER / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_policies"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"           # MUST be the same model as Step 3
LLM_MODEL = "gemini-3.5-flash-lite"

TOP_K = 4
MIN_SCORE = 0.60

NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

SYSTEM_PROMPT = f"""You are the TechNova HR assistant. You answer employee questions about TechNova company policies.

Rules:
1. Answer ONLY with information from the sources given to you. Do not use outside knowledge.
2. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" Do not guess.
3. Some sources are current rules (version 4.0, effective 1 April 2026) and some are old, archived rules (version 3.0, 2025). Give the current rule, unless the user asks about the old one.
4. After each fact, add the source number in square brackets, like [Source 1].
5. Keep the answer short and clear: a few sentences or a short list."""


# ---------------------------------------------------------------
# Load everything once (the app caches these, so it's fast)
# ---------------------------------------------------------------
def load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL)


def load_collection():
    client = chromadb.PersistentClient(path=str(DB_FOLDER))
    return client.get_collection(COLLECTION_NAME)


def load_llm():
    load_dotenv(PROJECT_FOLDER / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(f"GEMINI_API_KEY not found. Put it in {PROJECT_FOLDER / '.env'}")
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------
# 1. RETRIEVE
# ---------------------------------------------------------------
def retrieve(question, embedder, collection, top_k=TOP_K, min_score=MIN_SCORE):
    question_vector = embedder.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[question_vector], n_results=top_k)

    found = []
    for chunk_id, text, meta, distance in zip(
        results["ids"][0], results["documents"][0],
        results["metadatas"][0], results["distances"][0],
    ):
        score = 1 - distance                       # cosine distance -> similarity
        if score < min_score:
            continue
        found.append({
            "chunk_id": chunk_id,
            "score": round(score, 3),
            "source": meta.get("source", "?"),
            "page": meta.get("page", "?"),
            "category": meta.get("category", ""),
            "text": text,
        })
    return found


def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        header = f"[Source {i}: {chunk['source']}, page {chunk['page']}]"
        parts.append(header + "\n" + chunk["text"])
    return "\n\n".join(parts)


# ---------------------------------------------------------------
# 2. GENERATE
# ---------------------------------------------------------------
def generate(question, found, llm, model=LLM_MODEL):
    if not found:                                  # nothing relevant: don't call the LLM
        return NO_ANSWER
    user_message = f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}"
    response = llm.models.generate_content(
        model=model,
        contents=user_message,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return (response.text or "").strip() or NO_ANSWER


# ---------------------------------------------------------------
# 3. CITATIONS: which sources did the answer really use?
# ---------------------------------------------------------------
def find_citations(answer):
    """'... 26 weeks [Source 1, Source 3]' -> {1, 3}.  Also handles [Source 1, 2]."""
    cited = set()
    for group in re.findall(r"\[([^\]]*Source[^\]]*)\]", answer, flags=re.IGNORECASE):
        cited.update(int(n) for n in re.findall(r"\d+", group))
    return cited


def ask(question, embedder, collection, llm, top_k=TOP_K, min_score=MIN_SCORE, model=LLM_MODEL):
    """The full RAG pipeline. Returns the answer, all retrieved chunks, and the cited numbers."""
    found = retrieve(question, embedder, collection, top_k, min_score)
    answer = generate(question, found, llm, model)
    cited = {n for n in find_citations(answer) if 1 <= n <= len(found)}
    return {"answer": answer, "chunks": found, "cited": cited}

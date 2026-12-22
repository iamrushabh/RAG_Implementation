"""
RAG ENGINE V2 (kept to compare: the app now uses rag_engine.py = v3)
evaluate_search_v3.py imports this file to measure v2.

Functions in this file, in order:
    load_embedder()        load the embedding model             (Step 3)
    load_collection()      open the ChromaDB collection         (Step 4)
    load_llm()             connect to Gemini                    (Step 6)
    asks_about_old_rules() does the question ask for 2025 rules? (Step 5)
    retrieve()             find the best chunks                 (Step 5)
    source_label()         "Leave_Policy.pdf, 4.1 ..., page 11" (Step 5)
    build_context()        put the chunks together for Gemini   (Step 6)
    generate()             Gemini writes the answer             (Step 6)
    find_citations()       which [Source N] the answer used
    ask()                  retrieve + generate in one call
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
# SETTINGS (change things here)
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                  # Step_8_Streamlit_App
RAG_FOLDER = THIS_FOLDER.parent                      # rag_chatbot
PROJECT_FOLDER = RAG_FOLDER.parent                   # Tech_Nova_Solutions (where .env is)

DB_FOLDER = RAG_FOLDER / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_v2"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"           # must be the same model as Step 3
LLM_MODEL = "gemini-3.5-flash-lite"

TOP_K = 6                  # how many chunks we send to Gemini
MIN_SCORE = 0.60           # chunks with a lower similarity are skipped

# If the question has one of these, we also search the old 2025 rules
OLD_RULE_WORDS = [
    "2025", "version 3", "v3", "archived",
    "old policy", "old policies", "old rule", "old version",
    "previous policy", "previous version",
]

NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

SYSTEM_PROMPT = f"""You are the TechNova HR assistant. You answer employee questions about TechNova company policies.

Rules:
1. Answer ONLY with information from the sources given to you. Do not use outside knowledge.
2. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" Do not guess.
3. Each source has a line with its document, version and section.
   "Current policy (version 4.0...)" means the rule applies now.
   "ARCHIVED old policy (version 3.0, 2025)" means the rule no longer applies.
   Give the current rule. Use ARCHIVED sources only when the user asks about the old or 2025 rules, and then say clearly that it is the old rule.
4. After each fact, add the source number in square brackets, like [Source 1].
5. Keep the answer short and clear: a few sentences or a short list."""


# ---------------------------------------------------------------
# LOAD (the app does this only once)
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
# STEP 5: RETRIEVE
# ---------------------------------------------------------------
def asks_about_old_rules(question):
    question = question.lower()
    return any(word in question for word in OLD_RULE_WORDS)


def retrieve(question, embedder, collection, top_k=TOP_K, min_score=MIN_SCORE):
    # 1. Hide the old 2025 rules, unless the user asks for them
    if asks_about_old_rules(question):
        where = None
    else:
        where = {"version": {"$ne": "archived"}}

    # 2. Search
    question_vector = embedder.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[question_vector], n_results=top_k, where=where)

    # 3. Keep the good chunks
    found = []
    for i in range(len(results["ids"][0])):
        score = 1 - results["distances"][0][i]          # distance -> similarity
        if score < min_score:
            continue
        meta = results["metadatas"][0][i]
        found.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "score": round(score, 3),
            "source": meta["source"],
            "section": meta["section"],
            "version": meta["version"],                 # current / archived / reference
            "page": meta["page"],                       # 0 for Word files
            "category": meta["category"],
        })
    return found


def source_label(chunk):
    label = f"{chunk['source']}, {chunk['section']}"
    if chunk["page"] > 0:                               # Word files have no page
        label += f", page {chunk['page']}"
    return label


# ---------------------------------------------------------------
# STEP 6: GENERATE
# ---------------------------------------------------------------
def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)


def generate(question, found, llm, model=LLM_MODEL):
    if not found:                                       # nothing found: don't call Gemini
        return NO_ANSWER

    user_message = f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}"
    response = llm.models.generate_content(
        model=model,
        contents=user_message,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return (response.text or "").strip() or NO_ANSWER


# ---------------------------------------------------------------
# CITATIONS
# ---------------------------------------------------------------
def find_citations(answer):
    # "... 26 weeks [Source 1, Source 3]" -> {1, 3}
    cited = set()
    for group in re.findall(r"\[([^\]]*Source[^\]]*)\]", answer, flags=re.IGNORECASE):
        for number in re.findall(r"\d+", group):
            cited.add(int(number))
    return cited


# ---------------------------------------------------------------
# EVERYTHING TOGETHER (the app and evaluation.py call this)
# ---------------------------------------------------------------
def ask(question, embedder, collection, llm, top_k=TOP_K, min_score=MIN_SCORE, model=LLM_MODEL):
    found = retrieve(question, embedder, collection, top_k, min_score)
    answer = generate(question, found, llm, model)
    cited = {n for n in find_citations(answer) if 1 <= n <= len(found)}   # ignore numbers that don't exist
    return {"answer": answer, "chunks": found, "cited": cited}

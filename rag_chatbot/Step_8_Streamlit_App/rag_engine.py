"""
RAG ENGINE (v3): connects the app to the v3 chatbot (no screen code here)

The chatbot itself is in Step_7_Improve_and_Evaluate:
    retriever_v3.py   Step 5: meaning search + word search -> join -> re-rank -> cut-off
    chatbot_v3.py     Step 6: Gemini plans the searches -> retrieve -> Gemini answers

Functions in this file:
    chunk_count()      how many chunks are in the database
    source_label()     "Leave_Policy.pdf, 4.1 ..., page 11"
    find_citations()   which [Source N] the answer used
    ask()              question (+ chat history) -> answer, chunks, citations, searches

The old v2 engine is kept in rag_engine_v2.py, to compare.
"""
import re
import sys
from pathlib import Path

THIS_FOLDER = Path(__file__).parent                  # Step_8_Streamlit_App
RAG_FOLDER = THIS_FOLDER.parent                      # rag_chatbot
PROJECT_FOLDER = RAG_FOLDER.parent                   # Tech_Nova_Solutions (where .env is)

# Load the v3 chatbot. This loads the models and the database once (about 30 seconds).
sys.path.append(str(RAG_FOLDER / "Step_7_Improve_and_Evaluate"))
import retriever_v3 as retriever                     # noqa: E402  Step 5
import chatbot_v3 as bot                             # noqa: E402  Step 6

# ---------------------------------------------------------------
# SETTINGS (only shown here: change them in retriever_v3.py and chatbot_v3.py)
# ---------------------------------------------------------------
COLLECTION_NAME = retriever.COLLECTION_NAME          # technova_v3
EMBEDDING_MODEL = retriever.EMBEDDING_MODEL
RERANK_MODEL = retriever.RERANK_MODEL
LLM_MODEL = bot.LLM_MODEL
TOP_K = retriever.TOP_K                              # at most 6 chunks per search
MIN_RERANK_SCORE = retriever.MIN_RERANK_SCORE        # weaker chunks are dropped
MAX_CHUNKS = bot.MAX_CHUNKS                          # at most 8 chunks when there are several searches
NO_ANSWER = bot.NO_ANSWER


def chunk_count():
    return retriever.collection.count()


def source_label(chunk):
    return retriever.source_label(chunk)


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
def ask(question, history=()):
    """history = list of (question, answer) pairs from this chat, oldest first."""
    result = bot.ask(question, history)                  # plan -> retrieve -> answer
    found, answer = result["chunks"], result["answer"]
    cited = {n for n in find_citations(answer) if 1 <= n <= len(found)}   # ignore numbers that don't exist
    return {"answer": answer, "chunks": found, "cited": cited, "searches": result["searches"]}

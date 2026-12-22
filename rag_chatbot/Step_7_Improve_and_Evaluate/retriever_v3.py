"""
RETRIEVER V3
1. Search by meaning  (vectors)   -> 50 chunks
2. Search by words    (BM25)      -> 50 chunks
3. Join both lists    (RRF)       -> best 20
4. Re-rank            (a small model reads question + chunk) -> best 6
5. Cut off the weak chunks        -> 1 to 6 chunks go to the LLM
"""
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
DB_FOLDER = Path(__file__).parent.parent / "Step_4_Vector_Database" / "chroma_db"
COLLECTION_NAME = "technova_v3"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"                     # same model as Step 3
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"   # a fixed model version

SEARCH_K = 50              # chunks from each search
RERANK_K = 20              # chunks the re-ranker reads
TOP_K = 6                  # at most this many chunks go to the LLM
MIN_RERANK_SCORE = -3      # weaker chunks are dropped (the best one always stays)

# bge models work a little better when the QUESTION starts with this sentence
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "

OLD_RULE_WORDS = [
    "2025", "version 3", "v3", "archived",
    "old policy", "old policies", "old rule", "old version",
    "previous policy", "previous version",
]

# Very common words that don't help the word search
STOP_WORDS = set("""a an the is are was were be do does did i my me we you your of to in on for and or if it
what which who how when where can will with at by from this that have has had am not no as many much get
there their they after before""".split())


# ---------------------------------------------------------------
# Load everything once
# ---------------------------------------------------------------
def get_words(text):
    """'How many Leaves?' -> ['leave']   (small letters, no common words, no plural s)"""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


embedder = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder(RERANK_MODEL, max_length=512, revision=RERANK_REVISION)
collection = chromadb.PersistentClient(path=str(DB_FOLDER)).get_collection(COLLECTION_NAME)

everything = collection.get()
ALL_IDS = everything["ids"]
CHUNKS = {}                                                    # chunk_id -> the chunk
for chunk_id, text, meta in zip(ALL_IDS, everything["documents"], everything["metadatas"]):
    CHUNKS[chunk_id] = {"chunk_id": chunk_id, "text": text, **meta}

bm25 = BM25Okapi([get_words(text) for text in everything["documents"]])


# ---------------------------------------------------------------
# 1. Search by meaning
# ---------------------------------------------------------------
def asks_about_old_rules(question):
    question = question.lower()
    return any(word in question for word in OLD_RULE_WORDS)


def search_by_meaning(question):
    where = None if asks_about_old_rules(question) else {"version": {"$ne": "archived"}}
    vector = embedder.encode(QUESTION_PREFIX + question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[vector], n_results=SEARCH_K, where=where)
    return results["ids"][0]                                   # chunk ids, best first


# ---------------------------------------------------------------
# 2. Search by words
# ---------------------------------------------------------------
def search_by_words(question):
    scores = bm25.get_scores(get_words(question))
    show_old = asks_about_old_rules(question)

    found = []
    for chunk_id, score in zip(ALL_IDS, scores):
        if score <= 0:
            continue                                           # no word in common
        if CHUNKS[chunk_id]["version"] == "archived" and not show_old:
            continue                                           # hide the old 2025 rules
        found.append((score, chunk_id))

    found.sort(reverse=True)
    return [chunk_id for score, chunk_id in found[:SEARCH_K]]


# ---------------------------------------------------------------
# 3. Join the two lists (Reciprocal Rank Fusion)
# ---------------------------------------------------------------
def join_lists(*lists):
    points = {}
    for ids in lists:
        for place, chunk_id in enumerate(ids, start=1):
            points[chunk_id] = points.get(chunk_id, 0) + 1 / (60 + place)
    return sorted(points, key=points.get, reverse=True)


# ---------------------------------------------------------------
# 4. Re-rank
# ---------------------------------------------------------------
def rerank(question, ids):
    pairs = [(question, CHUNKS[chunk_id]["text"]) for chunk_id in ids]
    scores = reranker.predict(pairs)

    found = []
    for chunk_id, score in zip(ids, scores):
        found.append({**CHUNKS[chunk_id], "score": round(float(score), 3)})
    found.sort(key=lambda chunk: chunk["score"], reverse=True)
    return found


# ---------------------------------------------------------------
# 5. Everything together, with the cut-off
# ---------------------------------------------------------------
def retrieve(question, top_k=TOP_K):
    ids = join_lists(search_by_meaning(question), search_by_words(question))
    found = rerank(question, ids[:RERANK_K])[:top_k]
    strong = [chunk for chunk in found if chunk["score"] >= MIN_RERANK_SCORE]
    return strong or found[:1]                                 # always keep the best one


def source_label(chunk):
    label = f"{chunk['source']}, {chunk['section']}"
    if chunk["page"] > 0:
        label += f", page {chunk['page']}"
    return label


def build_context(found):
    parts = []
    for i, chunk in enumerate(found, start=1):
        parts.append(f"[Source {i}: {source_label(chunk)}]\n{chunk['text']}")
    return "\n\n".join(parts)


if __name__ == "__main__":
    for question in ["Does a sabbatical count towards gratuity service?",
                     "When do I get my relieving and experience letters?",
                     "Is Makar Sankranti a holiday in Pune?"]:
        print("\n" + question)
        for chunk in retrieve(question):
            print(f"  {chunk['score']:>7.3f}  {source_label(chunk)}")

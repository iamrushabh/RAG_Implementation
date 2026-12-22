"""
EVALUATE THE SEARCH (no Gemini, free)
Runs the 100 test questions through each version of the search and prints one line per version.
"""
import sys
from pathlib import Path

RAG_FOLDER = Path(__file__).parent.parent
sys.path.append(str(RAG_FOLDER / "Step_8_Streamlit_App"))

import evaluation as ev                                        # noqa: E402  has_evidence, load_tests
import rag_engine_v2 as v2                                     # noqa: E402  the v2 search
import retriever_v3 as v3                                      # noqa: E402

v2_collection = v3.chromadb.PersistentClient(path=str(v3.DB_FOLDER)).get_collection("technova_v2")


def to_chunks(ids):
    return [v3.CHUNKS[chunk_id] for chunk_id in ids[:v3.TOP_K]]


def v2_search(question):
    return v2.retrieve(question, v3.embedder, v2_collection, top_k=6)


def meaning_only(question):
    return to_chunks(v3.search_by_meaning(question))


def hybrid(question):
    return to_chunks(v3.join_lists(v3.search_by_meaning(question), v3.search_by_words(question)))


def hybrid_rerank(question):
    ids = v3.join_lists(v3.search_by_meaning(question), v3.search_by_words(question))
    return v3.rerank(question, ids[:v3.RERANK_K])[:v3.TOP_K]


VERSIONS = {
    "v2 (today)": v2_search,
    "v3 chunks, meaning only": meaning_only,
    "+ hybrid": hybrid,
    "+ re-ranking": hybrid_rerank,
    "+ cut-off (= final v3)": v3.retrieve,
}


def measure(search, tests):
    hits = points = useful = words = 0
    missed = []
    for test in tests:
        chunks = search(test["question"])
        result = ev.search_checks(test, chunks)
        hits += result["hit"]
        if result["rank"]:
            points += 1 / result["rank"]
        if not result["hit"]:
            missed.append(test["id"])
        with_fact = [c for c in chunks if any(ev.has_evidence(c, e) for e in test["evidence"])]
        useful += len(with_fact) / max(1, len(chunks))
        words += sum(len(c["text"].split()) for c in chunks)
    n = len(tests)
    return 100 * hits / n, points / n, 100 * useful / n, words / n, missed


if __name__ == "__main__":
    tests = [t for t in ev.load_tests() if t.get("answerable", True)]   # skip "should refuse" questions
    print(f"Test file: {ev.TEST_FILE.name} ({len(tests)} questions with an answer)\n")
    print(f"{'Version':<26}{'Hit rate':>9}{'MRR':>8}{'Useful':>9}{'Words':>7}")
    for name, search in VERSIONS.items():
        hit, mrr, useful, words, missed = measure(search, tests)
        print(f"{name:<26}{hit:>8.0f}%{mrr:>8.3f}{useful:>8.0f}%{words:>7.0f}")
    print("\nStill missed by the final version:", ", ".join(missed))

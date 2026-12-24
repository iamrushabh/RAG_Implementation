"""
CHATBOT V3
1. Plan      : Gemini turns the question into 1 to 3 short search questions
2. Retrieve  : retriever_v3 runs once for each search question
3. Answer    : Gemini answers from the chunks, with [Source N]
"""
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retriever_v3 import build_context, rerank, retrieve, source_label

PROJECT_FOLDER = Path(__file__).parent.parent.parent
LLM_MODEL = "gemini-3.5-flash-lite"
MAX_SEARCHES = 3           # search questions per user question
MAX_CHUNKS = 8             # chunks for the LLM when there are several searches
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

load_dotenv(PROJECT_FOLDER / ".env")
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ---------------------------------------------------------------
# 1. Plan the searches
# ---------------------------------------------------------------
PLAN_PROMPT = f"""You prepare searches for an HR policy search engine. Do NOT answer the question.

Write 1 to {MAX_SEARCHES} short search questions that together find everything needed for the answer.
- A simple question needs only 1 search question. Keep its words.
- If it asks for several things, write one search question for each thing.
- If it describes a personal situation, use policy words.
  "I want to visit my village for 5 days" -> "Which leave type is for planned personal travel?",
  "What is the maximum number of days of casual leave in a row?", "How early must planned leave be applied for?"
- If it is a follow-up ("and for interns?"), use the chat history to make it complete.
- Keep grades, numbers, dates, places and years. Write "2025" only if the user asks about old rules.
- Do not invent facts.

Return only a JSON list of strings."""


def plan_searches(question, history=()):
    """history = list of (question, answer) pairs from this chat, oldest first."""
    past = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
    searches = []
    for attempt in range(3):                                   # Gemini busy (429/503)? try 3 times
        try:
            response = gemini.models.generate_content(
                model=LLM_MODEL,
                contents=f"Chat history:\n{past or '(none)'}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(
                    system_instruction=PLAN_PROMPT,
                    response_mime_type="application/json",     # Gemini must return JSON
                    temperature=0,
                ),
            )
            searches = [s for s in json.loads(response.text) if isinstance(s, str) and s.strip()]
            break                                              # it worked
        except Exception as error:
            busy = "429" in str(error) or "503" in str(error)
            daily_limit = "per day" in str(error).lower()          # waiting 10 seconds won't help
            if busy and not daily_limit and attempt < 2:
                print("Gemini is busy, planning again in 10 seconds...")
                time.sleep(10)
            else:
                print("Planning failed, using the question as it is:", error)
                break
    return searches[:MAX_SEARCHES] or [question]


# ---------------------------------------------------------------
# 2. Retrieve for every search, then take turns
# ---------------------------------------------------------------
def retrieve_all(searches, question=None):
    if len(searches) == 1:
        return retrieve(searches[0])

    results = [retrieve(search) for search in searches]
    found = []
    used = set()
    for place in range(max(len(r) for r in results)):          # all 1st places, then all 2nd places, ...
        for result in results:
            if place < len(result) and result[place]["chunk_id"] not in used:
                used.add(result[place]["chunk_id"])
                found.append(result[place])
    found = found[:MAX_CHUNKS]

    if question:                                               # best chunk for the REAL question first
        found = rerank(question, [chunk["chunk_id"] for chunk in found])
    return found


# ---------------------------------------------------------------
# 3. Answer
# ---------------------------------------------------------------
ANSWER_PROMPT = f"""You are the TechNova HR assistant. You answer employee questions about TechNova company policies.

Rules:
1. Answer ONLY with information from the sources given to you. Do not use outside knowledge.
2. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" Do not guess.
   If they answer only a part, give that part and say what is missing.
3. Each source has a line with its document, version and section.
   "Current policy (version 4.0...)" means the rule applies now.
   "ARCHIVED old policy (version 3.0, 2025)" means the rule no longer applies.
   "Reference" can show old and new values side by side. Give the 2026 (v4.0) value.
   Use old rules only when the user asks about them, and then say clearly that it is the old rule.
4. The user may describe a personal situation. Apply the rules in the sources to it, and say which rule you used.
5. If the answer depends on something the user did not say (for example the grade), give the rule for each case
   in a short list, or ask for that detail.
6. After each fact, add the source number in square brackets, like [Source 1].
7. Keep the answer short and clear: a few sentences or a short list."""


def ask(question, history=()):
    searches = plan_searches(question, history)
    found = retrieve_all(searches, question)
    response = gemini.models.generate_content(
        model=LLM_MODEL,
        contents=f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}\n"
                 f"(Meaning: {' | '.join(searches)})",
        config=types.GenerateContentConfig(system_instruction=ANSWER_PROMPT, temperature=0),
    )
    answer = (response.text or "").strip() or NO_ANSWER
    return {"answer": answer, "chunks": found, "searches": searches}


if __name__ == "__main__":
    history = []
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if question == "":
            break
        result = ask(question, history)
        print("\nSearches:", result["searches"])
        print("\n" + result["answer"] + "\n")
        for i, chunk in enumerate(result["chunks"], start=1):
            print(f"  [Source {i}] {source_label(chunk)}  ({chunk['score']})")
        history.append((question, result["answer"]))

# Step 6 (v3): Generation for Tricky Questions

In Step 5 (v3) you built `retriever_v3.py`: hybrid search + re-ranking + cut-off.

In this step we connect it to **Gemini**. v3 adds one big idea: **before searching, Gemini plans the searches.** This helps with tricky questions, follow-up questions, and questions that need several rules.

> For v2, see [GENERATION_V2_GUIDE.md](GENERATION_V2_GUIDE.md).

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ✅ 5. RETRIEVER ──► ⏭️ 6. GENERATION
                                                                              (retriever_v3.py)   (chatbot_v3.py)
```

**Before you start**, check:

- [ ] `rag_chatbot/Step_7_Improve_and_Evaluate/retriever_v3.py` exists (section 4 of the [Step 5 v3 guide](../Step_5_Retriever/RETRIEVER_V3_GUIDE.md))
- [ ] `Tech_Nova_Solutions/.env` has your `GEMINI_API_KEY`

Nothing new to install.

---

## 1. What is different this time?

**v2:** question → search → Gemini answers. **1 Gemini call.**

**v3:**

```
question + chat history
      │
      ▼
1. PLAN      Gemini writes 1 to 3 short searches     ◄── Gemini call 1 (NEW)
      │
      ▼
2. RETRIEVE  retriever_v3 runs once for each search, then the results are mixed (max 8 chunks)
      │
      ▼
3. ANSWER    Gemini answers from the chunks, with [Source N]   ◄── Gemini call 2
```

| | v2 | v3 |
|---|---|---|
| Retriever | `retriever_v2.py` | **`retriever_v3.py`** |
| Plans the searches | No | **Yes** (call 1) |
| Follow-ups ("and for interns?") | Not understood | **Uses the chat history** |
| Rules for Gemini | 5 | **7** (apply rules to a situation, missing details, partial answers) |
| `temperature` | default | **0** (same answer every time) |
| Gemini calls per question | 1 | **2** |

### Why plan? Three real problems

All results below are **real**, from your `technova_v3`.

**Problem 1: the question uses words no policy has.**

```
Q: I want to visit Elephanta Caves for 5 days. What kind of leave should I apply for?
  [1]  -5.811  Leave_Policy.pdf, 4.9 Bereavement Leave, page 13
```

The retriever finds only **bereavement leave**, which is wrong. The policies never mention "Elephanta Caves", and the real question (*which leave for a personal trip?*) is hidden inside a story.

**Problem 2: follow-up questions have no topic.**

```
Q: and for interns?
  [1]   3.146  Employee_Handbook.pdf, 16.2 Intern, page 19
  [2]   2.197  Employee_Handbook.pdf, 3.1 Categories of employment, page 10
  ...
```

"and for interns?" **what**? The retriever doesn't know the previous question was about casual leave, so it finds chunks about interns in general.

**Problem 3: one question needs several rules.**

The Elephanta question needs: which leave type, how many days in a row, and how early to apply. That's three different sections. One search can't find all three.

**The fix:** let Gemini rewrite the question **first**, in policy words, before we search.

---

## 2. Build it step by step

Open `rag_chatbot/Step_6_Generation/` and create a new notebook: `step6generation_v3.ipynb`.

### Step 2.1: Connect to Gemini

The same as v2:

```python
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv("../../.env")                        # .env is two folders up
api_key = os.getenv("GEMINI_API_KEY")
print("Key found?", api_key is not None)         # never print the key itself

LLM_MODEL = "gemini-3.5-flash-lite"
gemini = genai.Client(api_key=api_key)
```

You should see: `Key found? True`.

### Step 2.2: Import the v3 retriever

```python
import sys
sys.path.append("../Step_7_Improve_and_Evaluate")      # where retriever_v3.py is
from retriever_v3 import retrieve, rerank, build_context, source_label

print(len(retrieve("How many casual leave days do I get?")), "chunks found")
```

It loads the two models and the database (about 30 seconds the first time). Then you should see a number from 1 to 6, for example `6 chunks found`.

- We import 3 things: `retrieve` (find chunks), `build_context` (chunks → text for Gemini), `source_label` (a chunk → "file, section, page").

### Step 2.3: The planning rules

These are the instructions for **Gemini call 1**. Gemini must **not** answer here. It only writes searches:

```python
MAX_SEARCHES = 3           # search questions per user question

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
```

Each line solves one problem:

| Rule | Solves |
|---|---|
| "A simple question needs only 1 search. Keep its words." | Simple questions stay simple |
| "one search question for each thing" | Problem 3: several rules |
| "use policy words" + the village example | Problem 1: story questions |
| "use the chat history" | Problem 2: follow-ups |
| "Keep grades, numbers... Write 2025 only if..." | Gemini mustn't drop `G3` or add "2025" (which would turn on the old rules) |
| "Return only a JSON list" | So Python can read the answer |

### Step 2.4: Plan the searches (Gemini call 1)

```python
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


print(plan_searches("How many casual leave days do I get?"))
print(plan_searches("I want to visit Elephanta Caves for 5 days. What kind of leave should I apply for?"))
```

**It will look something like this** (Gemini writes them, so your words may differ):

```
['How many casual leave days do I get?']
['Which leave type is for planned personal travel?', 'What is the maximum number of days of casual leave in a row?', 'How early must planned leave be applied for?']
```

Line by line:

- **`history[-3:]`** = only the **last 3** questions and answers. Enough for follow-ups, and it keeps the message short.
- **`past or '(none)'`** = if there's no history yet, write "(none)".
- **`response_mime_type="application/json"`** = Gemini **must** reply in JSON, so `json.loads` can read it.
- **`temperature=0`** = no creativity: the same question gives the same searches.
- **`if isinstance(s, str) and s.strip()`** = keep only real, non-empty texts.
- **`try / except`** = if Gemini fails (no internet, quota, bad JSON), we **don't crash**. We search with the question as it is.
- **`searches[:MAX_SEARCHES] or [question]`** = at most 3 searches. If the list is empty, use the original question.

> 💡 **The fallback matters.** Planning is a nice extra. If it fails, the bot still works, just like v2.

### Step 2.5: Retrieve for every search, then take turns

Each search gives up to 6 chunks. With 3 searches, that's up to 18, which is too many. So we **take turns**: all the 1st places, then all the 2nd places, and so on, up to **8** chunks:

```python
MAX_CHUNKS = 8             # chunks for Gemini when there are several searches


def retrieve_all(searches, question=None):
    if len(searches) == 1:
        return retrieve(searches[0])                           # simple question: as before

    results = [retrieve(search) for search in searches]       # one result list per search
    found = []
    used = set()                                               # chunk ids we already took
    for place in range(max(len(r) for r in results)):          # place 0, 1, 2, ...
        for result in results:                                 # search 1, search 2, search 3
            if place < len(result) and result[place]["chunk_id"] not in used:
                used.add(result[place]["chunk_id"])
                found.append(result[place])
    found = found[:MAX_CHUNKS]

    if question:                                               # best chunk for the REAL question first
        found = rerank(question, [chunk["chunk_id"] for chunk in found])
    return found
```

**Why take turns?** If we just put list 1, then list 2, then list 3, the 8 places could all go to search 1. Taking turns makes sure **every** search gets its best chunk in.

```
Search 1:  A1  A2  A3 ...
Search 2:  B1  B2  B3 ...
Search 3:  C1  C2  C3 ...

Taking turns:  A1 B1 C1  A2 B2 C2  A3 B3   (8 chunks)
```

- `used` stops the **same** chunk from being added twice, when two searches find it.
- `place < len(result)` = this list might be shorter, because the cut-off can leave only 1 chunk.
- **`if question:` re-sort.** Taking turns decides **which** 8 chunks we keep, but not the best **order**: place 1 always goes to search 1, even when search 3 found the real answer. So at the end, the re-ranker scores the 8 chunks against the **user's real question** and puts the best one first. The same chunks, just a better order. (Measured: MRR 0.682 → 0.751, hit rate unchanged.) The test below calls it without `question`, so you can see the taking turns.

Try it with the Elephanta searches:

```python
searches = ["Which leave type is for planned personal travel?",
            "What is the maximum number of days of casual leave in a row?",
            "How early must planned leave be applied for?"]

for i, chunk in enumerate(retrieve_all(searches), start=1):
    print(f"[{i}] {source_label(chunk)}")
```

**Real result:**

```
[1] Leave_Policy.pdf, 20.1 Leave refused twice before a planned trip, page 32
[2] Leave_Policy.pdf, 4.1 Casual Leave (CL), page 11
[3] Leave_Policy.pdf, 3.4 Minimum notice for planned leave, page 10
[4] Leave_Policy.pdf, 4. Leave Types and Entitlements, page 10
[5] Leave_Policy.pdf, 3.5 Maximum continuous leave, page 10
[6] Leave_Policy.pdf, 3.4 Minimum notice for planned leave, page 10
[7] Leave_Policy.pdf, 3.3 Half-day leave, page 10
[8] Leave_Policy.pdf, 3.4 Minimum notice for planned leave, page 10
```

✅ Compare with **one** search for the original question: only "Bereavement Leave". Now Gemini gets casual leave, the leave types table, maximum continuous leave, and the notice rule. Everything it needs.

- Places 1, 2, 3 are the **best** chunk of each search. That's the "take turns" idea working.
- `3.4` appears 3 times: they're **different chunks** of the same section (the section is longer than 80 words).

### Step 2.6: The answer rules

These are the instructions for **Gemini call 2**. Rules 1, 2, 3 and 6 are like v2. Rules 4 and 5 are **new**, and rule 2 and 3 have one new line each:

```python
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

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
```

| Rule | What's new | Example |
|---|---|---|
| 2 | "give that part and say what is missing" | Better than refusing when only half is found |
| 3 | "Reference ... Give the 2026 value" | Excel rows have **both** years: `2025 (v3.0): 40%; 2026 (v4.0): 50%` |
| **4** | **Apply** the rules to the user's story | "5 days for Elephanta" → casual leave allows max 3 days in a row, so use earned leave |
| **5** | Missing details | "What's my notice period?" depends on the grade → list per grade, or ask |

### Step 2.7: The `ask` function: plan → retrieve → answer

```python
def ask(question, history=()):
    searches = plan_searches(question, history)                # 1. PLAN      (Gemini call 1)
    found = retrieve_all(searches, question)                   # 2. RETRIEVE  (no Gemini)
    response = gemini.models.generate_content(                 # 3. ANSWER    (Gemini call 2)
        model=LLM_MODEL,
        contents=f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}\n"
                 f"(Meaning: {' | '.join(searches)})",
        config=types.GenerateContentConfig(system_instruction=ANSWER_PROMPT, temperature=0),
    )
    answer = (response.text or "").strip() or NO_ANSWER
    return {"answer": answer, "chunks": found, "searches": searches}
```

- Gemini gets the **original** question (so it answers what the user really asked) **and** the searches as `(Meaning: ...)` (so it knows how the question was understood).
- It returns a **dictionary** with 3 things: the answer, the chunks (for the sources), and the searches (so you can check the plan).
- `(response.text or "").strip() or NO_ANSWER` = if Gemini sends back nothing, use the "not found" sentence.

### Step 2.8: Try it, with a follow-up

```python
def show(question, history):
    result = ask(question, history)
    print("\nQ:", question)
    print("Searches:", result["searches"])
    print("Answer  :", result["answer"])
    for i, chunk in enumerate(result["chunks"], start=1):
        print(f"  [Source {i}] {source_label(chunk)}  ({chunk['score']})")
    history.append((question, result["answer"]))           # remember it for follow-ups


history = []
show("How many days of casual leave do I get?", history)
show("and for interns?", history)
```

**It will look something like this:**

```
Q: How many days of casual leave do I get?
Searches: ['How many days of casual leave do I get?']
Answer  : You get 8 days of casual leave a year [Source 1]. ...

Q: and for interns?
Searches: ['How many days of casual leave do interns get?']
Answer  : Interns don't get casual leave. They get 1.5 days of leave per month of internship [Source 1]. ...
  [Source 1] Leave_Policy.pdf, 4.4 Intern Leave, page 12  (6.984)
  ...
```

✅ Look at the **Searches** line of the second question. Gemini used the history to turn "and for interns?" into a complete question. With that search, the retriever finds `4.4 Intern Leave` first (real result: score 6.984). Without the history, it found general "Intern" sections.

- **`history.append(...)`** saves each question and answer, so the next question can use them.

> 💡 **Debugging tip:** always look at the `Searches:` line **first**. If the searches are bad, the answer will be bad too.

---

## 3. Cost and speed

| | v2 | v3 |
|---|---|---|
| Gemini calls per question | 1 | **2** |
| Time per question | about 2 seconds | **about 3 to 4 seconds** |

The free Gemini plan has a limit per minute. With 2 calls per question you reach it twice as fast. If you see **`429 RESOURCE_EXHAUSTED`**, wait a minute.

> 💡 **An idea for later:** call the planner **only when needed**, for example when the re-ranker's best score for the plain question is low. Simple questions would then need only 1 call. (Not tested yet.)

---

## 4. The complete file: `chatbot_v3.py`

Save it as **`rag_chatbot/Step_7_Improve_and_Evaluate/chatbot_v3.py`**, next to `retriever_v3.py`. The evaluation and the Streamlit app import it from there.

```python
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
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_7_Improve_and_Evaluate
..\..\ragenv\Scripts\python.exe chatbot_v3.py
```

Try these, one after the other:

```
I want to visit Elephanta Caves for 5 days. What kind of leave should I apply for?
How many days of casual leave do I get?
and for interns?
Is Makar Sankranti a holiday in Pune?
What is the notice period?
Can I bring my pet dog to the office?
```

What to look for:

| Question | Good sign |
|---|---|
| Elephanta Caves | 2 or 3 searches in policy words; the answer explains **which** leave and why (rule 4) |
| and for interns? | The search mentions **casual leave** and **interns** |
| Makar Sankranti | Answer from the Excel `Holiday Calendar` |
| Notice period | A list per grade, or a question about your grade (rule 5) |
| Pet dog | "I could not find this..." (rule 2) |

---

## 5. Common errors

| Error | Why | Fix |
|---|---|---|
| `ModuleNotFoundError: retriever_v3` | Python can't find the file | Save `chatbot_v3.py` in the **same** folder as `retriever_v3.py`. In the notebook, check the `sys.path.append` line. |
| `Gemini is busy, planning again in 10 seconds...` | Gemini is overloaded (`503`) or you made too many calls (`429`) | Nothing to do: it tries 3 times. If it still fails, you see the line below. Try again in a few minutes. |
| `Planning failed, using the question as it is: ...` | Gemini call 1 failed (internet, quota, JSON) | Not a crash: the bot still answers. Read the error text after the colon. |
| `429 RESOURCE_EXHAUSTED` | Too many Gemini calls per minute | Wait a minute. v3 uses 2 calls per question. |
| The answer uses a 2025 rule | The planner added "2025" | Check the `Searches:` line. The plan rule says "Write 2025 only if the user asks about old rules". |
| Stuck at "Loading" | The re-ranker tries to download | Check `revision=RERANK_REVISION` in `retriever_v3.py` (Step 5 v3 guide) |

---

## 6. Checklist

- [ ] `Key found? True`
- [ ] `retriever_v3` imports and finds chunks
- [ ] `plan_searches` gives **1** search for a simple question and **2 or 3** for the Elephanta question
- [ ] `retrieve_all` with the 3 Elephanta searches gives 8 chunks, starting with `20.1`, `4.1`, `3.4`
- [ ] "and for interns?" after the casual leave question gives a **complete** search
- [ ] `chatbot_v3.py` saved next to `retriever_v3.py` and runs

---

## 7. What this version does NOT handle yet

| # | Problem | Example | Fix later |
|---|---|---|---|
| 1 | **Bad plans give bad answers** | Gemini writes a search with the wrong words | Check `Searches:`; improve the examples in `PLAN_PROMPT` |
| 2 | **Splitting doesn't always help** | "I'm resigning with 20 days of EL. How is it paid, and when?" Its plain search already finds the right sections (real test), and 2 split searches brought in weaker chunks | Measure with the evaluation (next step) |
| 3 | **2 calls = slower and uses more quota** | Every simple question also pays for planning | Plan only when the first search is weak |
| 4 | **Correct answers are not checked yet** | The bot sounds sure even when it's wrong | Evaluate the answers: v3 guide, Step 6 |
| 5 | **History is only in memory** | Restarting the script forgets the chat | The Streamlit app keeps it during a session |

---

## 8. Next step: evaluate the answers

The chatbot works. Now **measure** it: are the answers **correct**? Gemini compares each answer with the expected one: correct, partly, wrong, or refused.

It's in the v3 guide, **Step 6: Evaluate the answers**: [`Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md`](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md)

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Query planning** | Gemini turns the user's question into 1 to 3 search questions **before** searching. |
| **Query rewriting** | Changing the user's words into policy words ("Elephanta trip" → "planned personal travel"). |
| **Query splitting** | One question that needs several rules → several searches. |
| **Chat history** | The last questions and answers, so follow-ups ("and for interns?") make sense. |
| **Take turns (round-robin)** | Mix the results: all 1st places, then all 2nd places, ... |
| **Fallback** | What happens when something fails: here, search with the question as it is. |
| **`temperature=0`** | No randomness: the same input gives the same output. |
| **JSON mode** | `response_mime_type="application/json"`: Gemini must reply in JSON. |

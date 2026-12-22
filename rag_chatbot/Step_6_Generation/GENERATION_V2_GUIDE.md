# Step 6 (v2): Generation with the Smarter Retriever

In Step 5 you built a smarter **retriever**: it finds chunks in PDFs **and** Word files, and hides the old 2025 rules.

In this step we connect it to **Gemini**, which reads the chunks and writes a short answer with sources. After this, your improved chatbot works from question to answer. 🎉

> New to this step? Read sections 1 to 3 of [GENERATION_GUIDE.md](GENERATION_GUIDE.md) first. They explain the idea, the API key and the model. This guide doesn't repeat them.

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. SMART CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ✅ 5. RETRIEVER ──► ⏭️ 6. GENERATION
                                                                                    (retriever_v2.py)   (Gemini writes the answer)
```

**Before you start**, check these two things:

- [ ] The file `rag_chatbot/Step_5_Retriever/retriever_v2.py` exists. If not, copy it from **section 4 of [RETRIEVER_V2_GUIDE.md](../Step_5_Retriever/RETRIEVER_V2_GUIDE.md)**. This step **imports** it.
- [ ] The file `Tech_Nova_Solutions/.env` has your `GEMINI_API_KEY`. You made it in the old Step 6.

Nothing new to install.

---

## 1. What is different this time?

| | Old generator | New generator (v2) |
|---|---|---|
| Retriever | `retriever.py` | **`retriever_v2.py`** |
| Can answer from | 9 PDFs | 9 PDFs + **6 Word files** |
| Old vs new rules | Gemini often had to **guess** which version a chunk was | Every chunk **says** its version in the first line, and a new **rule 3** explains it |
| Sources shown | File + page | File + **section** + page |
| Model | `gemini-3.5-flash-lite` | **The same** |

**Why this matters, a real example.** Your old chatbot got this question in your Step 8 evaluation:

```
Q: When must I return my laptop and access card after resigning?
A: I could not find this in the TechNova policy documents. Please contact HR.
```

That was honest, but not helpful. The answer is in a Word file that the old database didn't have. Now it does.

---

## 2. Build it step by step

Create a new notebook: `rag_chatbot/Step_6_Generation/step6generation_v2.ipynb`.

### Step 2.1: Connect to Gemini

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv("../../.env")                        # .env is two folders up
api_key = os.getenv("GEMINI_API_KEY")
print("Key found?", api_key is not None)         # never print the key itself

LLM_MODEL = "gemini-3.5-flash-lite"
gemini = genai.Client(api_key=api_key)
```

**You should see:** `Key found? True`.

> **Why the names `gemini` and `LLM_MODEL`?** In Step 5, `client` means **ChromaDB** and `MODEL_NAME` means the **embedding model**. If we use the same names for Gemini, one replaces the other and you get confusing errors. Different names keep them apart.

### Step 2.2: Import the new retriever

```python
import sys
sys.path.append("../Step_5_Retriever")           # tell Python where retriever_v2.py is
from retriever_v2 import retrieve, build_context, source_label
```

**You should see:**

```
Loading embedding model and database...
Ready. 1460 chunks in the database.
```

> It must say **1460**. If it says 419, the file still uses the old collection.

### Step 2.3: Write the rules for Gemini

Only **rule 3** is new. The other rules are the same as before:

```python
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
```

**Why rule 3 works now:** every chunk starts with the header you added in Step 2, for example:

```
Leave Policy | ARCHIVED old policy (version 3.0, 2025) - no longer applies | B3.8 Paternity Leave
```

So Gemini can **read** the version and doesn't have to guess.

> You now have **two protections** against old rules: the retriever **hides** them (Step 5), and rule 3 tells Gemini how to **treat** them when they do appear.

### Step 2.4: The `ask` function

```python
def ask(question):
    # 1. RETRIEVE: find the best chunks
    found = retrieve(question)

    # 2. Nothing good found? Don't call Gemini at all.
    if not found:
        return NO_ANSWER, []

    # 3. Put the sources and the question into one message
    user_message = f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}"

    # 4. GENERATE: send the rules + the message to Gemini
    response = gemini.models.generate_content(
        model=LLM_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return response.text or NO_ANSWER, found     # "or": if Gemini sends back no text
```

The steps are the same as in the old version. The improvement comes from **better chunks** and the **better rule 3**.

### Step 2.5: Look at the message before you send it

This doesn't call Gemini. It only shows what Gemini **would** read:

```python
question = "How many casual leave days do I get in a year?"
print(build_context(retrieve(question))[:456])
```

**You should see:**

```
[Source 1: Leave_Policy.pdf, 4.1 Casual Leave (CL), page 11]
Leave Policy | Current policy (version 4.0, effective 1 April 2026) | 4.1 Casual Leave (CL)
Casual leave of 8 days a year is meant for short, unplanned personal needs. A maximum of 3
consecutive days of CL can be taken at a time. CL cannot be taken during the notice period except
with manager approval, and unused CL lapses on 31 March.

[Source 2: Leave_Policy.pdf, 19.1 Entitlements, page 29]
```

The fact (**8 days**), the version and the source are all there. If a final answer is ever wrong, **look here first**:

- The right fact is **not** in the sources → fix the **retriever**.
- The right fact **is** there, but the answer is wrong → fix the **rules**.

### Step 2.6: Ask your first question

```python
def show_answer(question):
    answer, found = ask(question)
    print("\nQuestion:", question)
    print("Answer  :", answer)
    for i, chunk in enumerate(found, start=1):
        print(f"  [Source {i}] {source_label(chunk)}  (score {chunk['score']:.3f})")


show_answer("How many casual leave days do I get in a year?")
```

**It will look something like this.** Gemini writes the answer, so your words will be different, but the sources will be the same:

```
Question: How many casual leave days do I get in a year?
Answer  : You get 8 days of casual leave a year [Source 1]. ...
  [Source 1] Leave_Policy.pdf, 4.1 Casual Leave (CL), page 11  (score 0.839)
  [Source 2] Leave_Policy.pdf, 19.1 Entitlements, page 29  (score 0.787)
  [Source 3] Leave_Policy.pdf, 3.3 Half-day leave, page 10  (score 0.777)
  [Source 4] Leave_Policy.pdf, 3.5 Maximum continuous leave, page 10  (score 0.761)
```

---

## 3. Try the important questions

```python
show_answer("When must I return my laptop and access card after resigning?")    # Word file
show_answer("What was the paternity leave in the old 2025 policy?")              # old rule
show_answer("Can I bring my pet dog to the office?")                             # not in the documents
show_answer("What is the capital of France?")                                    # not about TechNova
```

**Read each answer and compare it with this table:**

| Question | A good answer | What it tests |
|---|---|---|
| Laptop and access card | **Within 2 working days** of the last working day | Word files work |
| Old paternity leave | **5 working days**, and it says this is the **old** rule (the current rule is 10) | Rule 3 works |
| Pet dog | "I could not find this…" | Rule 2 works. The retriever **does** find 2 weak chunks here, so Gemini must say no by itself |
| Capital of France | "I could not find this…" with **no sources** | The retriever found nothing, so Gemini was not even called |

> **The pet dog question is the most important one.** If Gemini invents a pet policy, that's a **hallucination**. Make rule 2 stricter and try again.

---

## 4. Measure the answers

In Step 5 you measured the **chunks**. Now we measure the **final answers**, with the same 28 questions:

```python
import json
import time

with open("../Step_8_Streamlit_App/test_set.json", encoding="utf-8") as f:
    tests = json.load(f)

PAUSE_SECONDS = 5            # wait between questions, to stay under the free limit
correct = cited = honest = 0
answerable = unanswerable = 0

for test in tests:
    answer, found = ask(test["question"])
    text = answer.lower()

    if test["type"] == "unanswerable":
        unanswerable += 1
        ok = NO_ANSWER.lower() in text                    # did it admit that it doesn't know?
        honest += ok
    else:
        answerable += 1
        ok = test["answer_contains"].lower() in text      # is the right fact in the answer?
        correct += ok
        cited += "[source" in text                        # does it show a source?

    if not ok:
        print("CHECK", test["id"], test["question"])
        print("   expected:", test["answer_contains"] or "I could not find this...")
        print("   answer  :", answer)
    time.sleep(PAUSE_SECONDS)

print(f"\nCorrect answers : {correct} / {answerable}")
print(f"With a source   : {cited} / {answerable}")
print(f"Honest 'no'     : {honest} / {unanswerable}")
```

This makes **26 Gemini calls** (two questions find no chunks, so they skip Gemini) and takes about **3 minutes**.

**How to read the result:**

- **`CHECK` doesn't always mean wrong.** It only looks for exact text. If the key is `7 calendar days` and Gemini writes "seven days", the answer is right but it still says `CHECK`. **Read the answer yourself.**
- **q15 (Vice President) will probably show `CHECK`.** The retriever doesn't find that chunk (you saw this in Step 5), so Gemini can't know the answer. "I could not find this" is the **correct behaviour** there.
- **Write your 3 scores down.** When you improve something later, run this again and compare.

---

## 5. The complete file: `generator_v2.py`

Save this as `rag_chatbot/Step_6_Generation/generator_v2.py`. Run it, and you can chat in your terminal.

> The Step 7 guide (Phase F1) also has a `generator_v2.py`. **You only need one of them, so use this one.** It also keeps the names `client` and `MODEL_NAME`, because the Step 7 evaluation script imports them.

```python
"""
GENERATOR V2
------------
1. Use retriever_v2 (Step 5) to find the best chunks
2. If nothing good was found -> say "I could not find this" (no Gemini call)
3. Otherwise, send the rules + chunks + question to Gemini
4. Gemini writes a short answer with [Source N] citations
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                  # Step_6_Generation
RAG_FOLDER = THIS_FOLDER.parent                      # rag_chatbot
PROJECT_FOLDER = RAG_FOLDER.parent                   # Tech_Nova_Solutions (where .env is)

MODEL_NAME = "gemini-3.5-flash-lite"
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

# ---------------------------------------------------------------
# Use the retriever from Step 5
# ---------------------------------------------------------------
sys.path.append(str(RAG_FOLDER / "Step_5_Retriever"))
from retriever_v2 import retrieve, build_context, source_label   # noqa: E402

# ---------------------------------------------------------------
# Connect to Gemini
# ---------------------------------------------------------------
load_dotenv(PROJECT_FOLDER / ".env")
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError(f"GEMINI_API_KEY not found. Put it in {PROJECT_FOLDER / '.env'}")
client = genai.Client(api_key=api_key)

# ---------------------------------------------------------------
# The rules for Gemini
# ---------------------------------------------------------------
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
# Step A: question -> answer (+ the chunks that were sent)
# ---------------------------------------------------------------
def ask(question):
    found = retrieve(question)
    if not found:
        return NO_ANSWER, []

    user_message = f"Sources:\n\n{build_context(found)}\n\nQuestion: {question}"
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_message,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return response.text or NO_ANSWER, found


# ---------------------------------------------------------------
# Step B: print the answer and its sources
# ---------------------------------------------------------------
def show_answer(question):
    answer, found = ask(question)
    print("\nAnswer:", answer)
    for i, chunk in enumerate(found, start=1):
        print(f"  [Source {i}] {source_label(chunk)}  (score {chunk['score']:.3f})")


# ---------------------------------------------------------------
# Chat: type questions, press Enter on an empty line to stop
# ---------------------------------------------------------------
if __name__ == "__main__":
    print(f"TechNova HR assistant v2 (model: {MODEL_NAME})")
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if question == "":
            break
        show_answer(question)
```

**How to run it** (from the `Tech_Nova_Solutions` folder):

```bash
cd rag_chatbot\Step_6_Generation
..\..\ragenv\Scripts\python.exe generator_v2.py
```

> **What was tested for this guide:** all the code was run with the real database, but with a **stand-in for Gemini** that returns fixed text, so your API key was not used. The chunks, sources and scores shown here are real. The example answer in Step 2.6 is only an illustration. **The real answers and the scores in section 4 come from your own run.**

---

## 6. Common errors

| Error | Cause | Fix |
|---|---|---|
| `No module named 'retriever_v2'` | The file isn't saved | Copy it from section 4 of the Step 5 (v2) guide into `Step_5_Retriever` |
| `Key found? False` | `.env` is missing or misnamed | It must be `Tech_Nova_Solutions\.env`, not `.env.txt` |
| `429` / `RESOURCE_EXHAUSTED` | Too many questions too fast | Wait a minute, or set `PAUSE_SECONDS = 10` |
| `503` / `UNAVAILABLE` | Gemini is busy | Wait and try again |
| `404` / model not found | The model name has changed | Check the model list in Google AI Studio |
| You changed `retriever_v2.py`, but nothing changes | The notebook still has the old version in memory | Restart the kernel |

---

## 7. Checklist

- [ ] The import shows **1460** chunks
- [ ] Casual leave → **8 days**
- [ ] Laptop → **2 working days**
- [ ] Old paternity leave → **5 working days**, marked as the old rule
- [ ] Pet dog → **"I could not find this…"**
- [ ] You ran section 4 and wrote down your 3 scores
- [ ] `generator_v2.py` is saved and runs

---

## 8. What this version does NOT handle yet

| # | Issue | In simple words | Fix later |
|---|---|---|---|
| 1 | **Follow-up questions** | "And for interns?" makes no sense alone, because each question is separate | Send the chat history and rewrite the question first |
| 2 | **All 4 sources are listed** | The list also shows sources the answer didn't use | Show only the numbers that appear in the answer |
| 3 | **Exact-word questions** (q15) | The right chunk isn't found | Hybrid search (Phase G of the [Step 7 guide](../Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_GUIDE.md)) |
| 4 | **Excel files** | Salary structure, holidays and settlement workbooks are missing | Ingest them in Step 1 |

---

## 9. Next step: the Streamlit app (Step 8)

The app is **already updated** with the same changes: the new collection, the filter for old rules, the section in the sources and the new rule 3. See section 5 of the [app guide](../Step_8_Streamlit_App/STREAMLIT_APP_GUIDE.md).

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Generation** | The LLM writes the answer. The "G" in RAG. |
| **System prompt** | The rules we give the LLM. |
| **Citation** | `[Source 1]`: shows where a fact came from. |
| **Hallucination** | When the LLM makes something up. |
| **Archived** | An old rule that no longer applies. |
| **Rate limit** | How many questions you may send per minute or per day. |

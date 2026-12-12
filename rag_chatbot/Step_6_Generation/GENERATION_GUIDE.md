# Step 6: Generation, a Beginner Guide (with Google Gemini)

In Step 5 we built a **retriever**: question in, best chunks out.

In this step we add the **"G"** in RAG (**G**eneration). We give the question **and** the chunks to an **LLM** (a large language model), and it writes a **short, clear answer** with **sources**. After this step, you have a **working chatbot**. 🎉

We use **Google Gemini**. You'll need a **Gemini API key**.

---

## 0. Where are we?

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ✅ 5. RETRIEVER ──► ⏭️ 6. GENERATION
                                                                                                    (LLM writes the answer)
```

**Before you start:** Step 6 **imports** `retriever.py` from Step 5. Create it first:

- [ ] `rag_chatbot/Step_5_Retriever/retriever.py` exists (copy it from **section 7 of the Step 5 guide**)
- [ ] Running `..\..\ragenv\Scripts\python.exe retriever.py` inside `Step_5_Retriever` works

---

## 1. What does "generation" add?

The retriever alone gives you **chunks of policy text**:

```
1. score 0.836 | Leave_Policy.pdf, page 41 | "has worked for at least 80 days in the 12 months before the expected date..."
2. score 0.826 | Leave_Policy.pdf, page 12 | "before the expected date of delivery is entitled to 26 weeks of paid..."
...
```

An employee doesn't want to read 4 chunks. They want **an answer**. The LLM reads the chunks **for** them and writes something like:

```
You are entitled to 26 weeks of paid maternity leave, of which up to 8 weeks can be taken before
delivery [Source 2]. From the third child onwards, it is 12 weeks [Source 2].
```

### The whole chatbot in one picture

```
 Employee's question
        │
        ▼
 ┌──────────────┐   best chunks    ┌──────────────────────────────┐
 │  RETRIEVER   │ ───────────────► │  PROMPT = instructions        │
 │  (Step 5)    │                  │         + chunks (sources)    │
 └──────────────┘                  │         + question            │
                                   └──────────────┬───────────────┘
                                                  │  sent to Google
                                                  ▼
                                         ┌─────────────────┐
                                         │     GEMINI      │
                                         └────────┬────────┘
                                                  ▼
                                     Answer + [Source 1], [Source 2]
```

> **The key idea of RAG:** the LLM does **not** answer from its own memory. It knows nothing about TechNova. It answers by **reading the sources we give it**, like an open-book exam. That's why the answer can be trusted and checked.

---

## 2. Get your Gemini API key and store it safely

### 2.1 Get the key

1. Go to **aistudio.google.com** and sign in with your Google account.
2. Click **Get API key**, then **Create API key**.
3. Copy the key.

### 2.2 Put it in a `.env` file (NOT in your code)

Create a file named exactly **`.env`** in the **`Tech_Nova_Solutions`** folder (the top folder, next to `requirements.txt`):

```
Tech_Nova_Solutions/
├── .env                  ◄── NEW: your secret key lives here
├── requirements.txt
├── ragenv/
└── rag_chatbot/
```

Its content is **one line** (use your real key, with no quotes and no spaces):

```
GEMINI_API_KEY=your_real_key_here
```

> ⚠️ **Why not just paste the key into the code?**
> An API key is like a **password plus credit card**. Anyone who has it can use your account. Code gets **shared, copied, screenshotted and uploaded** (e.g. to GitHub). A `.env` file stays on your laptop, and the code only **reads** it.
> - **Never** paste the key in a notebook cell, a chat or a screenshot.
> - If you ever use Git, add `.env` to `.gitignore`.
> - If a key leaks, **delete it** in AI Studio and create a new one.

> ⚠️ **Free tier and privacy:** Google's terms have historically allowed it to use what you send on the **free** tier to improve its products. Check the current Gemini API terms in AI Studio. Our dataset is **fictional**, so that's fine for learning. For a **real company's** documents, use a **paid** plan and check your company's rules first.

### 2.3 Install the libraries

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install google-genai python-dotenv
```

> ✅ I have **already installed** both in `ragenv` and added them to `requirements.txt`.
> - **`google-genai`**: Google's official library for Gemini. (Old tutorials use `google-generativeai`, a **different, outdated** package. Don't install that one.)
> - **`python-dotenv`**: reads the `.env` file.
>
> **Restart your notebook kernel** after installing.

---

## 3. Which model? (Important: tutorials are out of date!)

I checked Google's current model list (December 2026). **Many tutorials use `gemini-2.5-flash` or `gemini-1.5-flash`, but those are deprecated or shut down.** Google's own advice for **new projects** is **Gemini 4 Hydrogen** or **Gemini 3.5 Flash-Lite**.

We use **`gemini-3.5-flash-lite`**: it's **stable** (not a preview), fast and cheap, and our task (read 4 chunks and write a short answer) doesn't need a bigger model.

| Model | Status (Dec 2026) | Use it? |
|---|---|---|
| `gemini-3.5-flash-lite` | ✅ Stable, recommended by Google for new projects | **✅ Our choice** |
| `gemini-3.8-flash` | ✅ Stable, stronger | Good if answers are weak |
| `gemini-4-hydrogen` | Newest generation, used in Google's quickstart | Try it later |
| `gemini-2.5-flash` | ❌ Deprecated (requests are redirected) | No |
| `gemini-1.5-flash` | ❌ Shut down | No |

> Models change often. If you get a *"model not found"* error, check **aistudio.google.com/docs/models** and change `MODEL_NAME`. Section 4.2 shows how to list the models your key can use.

**Limits:** the free tier has limits on requests per minute and per day. Your exact limits are shown at **aistudio.google.com/rate-limit**. One question to our chatbot sends about **1,200 tokens** (I measured this), which is small. If you hit a limit, you'll get a `429` error. Just wait a minute.

> **Note about `temperature`:** older tutorials set `temperature` (a "creativity" setting) for factual answers. Google's docs say **newer Gemini models (3.6+ and 4) ignore it**, so we leave it out. Our **rules in the system prompt** do the job of keeping answers factual.

---

## 4. Build it step by step

Create a notebook: `rag_chatbot/Step_6_Generation/step6generation.ipynb`.

### Step 4.1: Load the key and connect to Gemini

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# The notebook is in rag_chatbot/Step_6_Generation; .env is two folders up
load_dotenv("../../.env")

api_key = os.getenv("GEMINI_API_KEY")
print("Key found?", api_key is not None)      # print True/False, NEVER the key itself

client = genai.Client(api_key=api_key)
```

- **`load_dotenv(...)`** reads `.env` and makes `GEMINI_API_KEY` available to Python.
- **`os.getenv("GEMINI_API_KEY")`** gets the value. If it's missing, you get `None`.
- **`genai.Client(api_key=...)`** is your **connection** to Gemini.
- `from google.genai import types` gives us the settings object we use in Step 4.5.

**You should see:** `Key found? True`. If `False`, check that the file is named exactly `.env` (not `.env.txt`!) and is in the `Tech_Nova_Solutions` folder.

> ⚠️ **Windows trap:** Notepad may save it as `.env.txt`. In File Explorer, turn on **View → File name extensions** to check.

### Step 4.2: Test the connection (a "hello" call)

```python
MODEL_NAME = "gemini-3.5-flash-lite"

response = client.models.generate_content(
    model=MODEL_NAME,
    contents="Say hello in one short sentence.",
)

print(response.text)
```

**You should see** a short hello message. If this works, your key and model are fine. ✅

- **`generate_content`** means "write a reply to this".
- **`contents`** is what you send (the user's message).
- **`response.text`** is the reply text.

Optional: see which models your key can use:

```python
for m in client.models.list():
    print(m.name)
```

### Step 4.3: Understand the two kinds of message

You send Gemini **two different things**:

| Part | Who is "speaking" | We use it for |
|---|---|---|
| **System instruction** | The developer (you) | **Rules**: how the assistant must behave |
| **Contents** | The employee | **The sources + the question** |

> **Analogy:** the **system instruction** is the **job description** you give a new HR assistant on day one. The **contents** is an employee walking up with a question and a folder of policy pages.

### Step 4.4: Write the rules (the system instruction)

This is the **most important text in the whole chatbot**. It tells the LLM how to behave:

```python
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

SYSTEM_PROMPT = f"""You are the TechNova HR assistant. You answer employee questions about TechNova company policies.

Rules:
1. Answer ONLY with information from the sources given to you. Do not use outside knowledge.
2. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" Do not guess.
3. Some sources are current rules (version 4.0, effective 1 April 2026) and some are old, archived rules (version 3.0, 2025). Give the current rule, unless the user asks about the old one.
4. After each fact, add the source number in square brackets, like [Source 1].
5. Keep the answer short and clear: a few sentences or a short list."""
```

Why each rule is there:

| Rule | Prevents this problem |
|---|---|
| 1. Only the sources | The LLM making up a policy from its general knowledge ("most companies give 12 days...") |
| 2. Say you don't know | **Hallucination**: confidently inventing an answer. (Remember the laptop question: its answer isn't in our database!) |
| 3. Prefer the current rules | The **old vs new rules** problem we saw in Steps 3 to 5 |
| 4. Cite sources | The employee can **check** the answer in the real PDF |
| 5. Short answers | Long, waffly replies |

> ⚠️ **Be honest about rule 3:** it only helps when the chunk text **says** which version it is. Many old-rule chunks don't mention "version 3.0", so the LLM can't always tell. The real fix is a `version` label in the metadata (our improvement list). Rule 3 is a cheap partial fix for now.

### Step 4.5: The `ask` function: retrieve, then generate

```python
import sys
sys.path.append("../Step_5_Retriever")          # tell Python where retriever.py is
from retriever import retrieve, build_context   # reuse Step 5!


def ask(question):
    # 1. RETRIEVE: find the best chunks (Step 5)
    found = retrieve(question)

    # 2. Nothing good found? Don't even ask the LLM.
    if not found:
        return NO_ANSWER, []

    # 3. Build the message: sources + question
    context = build_context(found)
    user_message = f"Sources:\n\n{context}\n\nQuestion: {question}"

    # 4. GENERATE: send rules + sources + question to Gemini
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    answer = response.text
    return answer, found
```

New things here:

- **`sys.path.append("../Step_5_Retriever")`**: Python only imports files from certain folders. This line **adds** the Step 5 folder to that list, so `from retriever import ...` works.
- **`if not found: return NO_ANSWER, []`**: if the retriever found nothing above `MIN_SCORE`, we **skip the LLM**. That saves time and quota, and the bot can't hallucinate. (Tested: *"What is the capital of France?"* returns `NO_ANSWER` **without** calling Gemini.)
- **`config=types.GenerateContentConfig(system_instruction=...)`**: this is where the **rules** go, separate from the employee's message.
- **It returns two things**: the `answer` **and** the `found` chunks, so we can show the sources.

### Step 4.6: See exactly what the LLM receives

Before calling the LLM, **look at the message** once. This is the best way to understand RAG:

```python
found = retrieve("How many weeks of maternity leave do I get?")
print(f"Sources:\n\n{build_context(found)}\n\nQuestion: How many weeks of maternity leave do I get?")
```

**Real output (shortened):**

```
Sources:

[Source 1: Leave_Policy.pdf, page 41]
has worked for at least 80 days in the 12 months before the expected date of delivery is entitled to 26 weeks of ...

[Source 2: Leave_Policy.pdf, page 12]
before the expected date of delivery is entitled to 26 weeks of paid maternity leave, of which up to 8 weeks ...

[Source 3: ...]
[Source 4: ...]

Question: How many weeks of maternity leave do I get?
```

That's **all** the LLM knows about TechNova: these 4 chunks. If the answer isn't in them, rule 2 tells it to say so.

### Step 4.7: Show the answer with its sources

```python
def show_answer(answer, found):
    print("\nAnswer:")
    print(answer)
    if found:
        print("\nSources:")
        for i, chunk in enumerate(found, start=1):
            print(f"  [Source {i}] {chunk['source']}, page {chunk['page']}  (score {chunk['score']})")


answer, found = ask("How many weeks of maternity leave do I get?")
show_answer(answer, found)
```

**It will look like this.** The answer is written by the LLM, so **your exact wording will be different**:

```
Answer:
You are entitled to 26 weeks of paid maternity leave, of which up to 8 weeks may be taken before
delivery [Source 2]. ...

Sources:
  [Source 1] Leave_Policy.pdf, page 41  (score 0.836)
  [Source 2] Leave_Policy.pdf, page 12  (score 0.826)
  [Source 3] Leave_Policy.pdf, page 40  (score 0.798)
  [Source 4] Leave_Policy.pdf, page 29  (score 0.789)
```

The `[Source 2]` in the answer matches `[Source 2] Leave_Policy.pdf, page 12` in the list. The employee can open that page and check. ✅

---

## 5. Test it with tricky questions

Try these and **read each answer carefully**:

| Question | What to check |
|---|---|
| How many weeks of maternity leave do I get? | Says **26 weeks**? Cites a source? |
| How many days of earned leave do I get in a year? | Says **18 days** (1.5 per month)? |
| Can I use ChatGPT for company work? | Says use the **company-approved AI assistant**? |
| What is the capital of France? | Says **"I could not find this…"** (and Gemini was not even called) |
| What happens to my laptop when I leave the company? | ⚠️ The answer is in a **DOCX** we never ingested. Does it **admit it doesn't know** (good), or **invent** something from weakly related chunks (bad)? |
| What was the rule for withdrawing a resignation in 2025? | Does it use the **old** (version 3.0) rules, since you asked for them? |

> **The laptop question is the most important test.** It shows whether rule 2 (don't guess) really works. If the LLM invents an answer, make rule 2 stricter, or raise `MIN_SCORE` in the retriever.

---

## 6. The complete file: `generator.py`

Save it as `rag_chatbot/Step_6_Generation/generator.py`. Run it, and you have a **chatbot in your terminal**.

```python
"""
SIMPLE GENERATOR (the "G" in RAG)
---------------------------------
1. Use the retriever (Step 5) to find the best chunks for the question
2. If nothing good was found -> say "I don't know" (no LLM call needed)
3. Otherwise, send the question + chunks to Google Gemini
4. Gemini writes a short answer, using ONLY the chunks, with [Source N] citations
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ---------------------------------------------------------------
# Settings and paths
# ---------------------------------------------------------------
THIS_FOLDER = Path(__file__).parent                  # Step_6_Generation
RAG_FOLDER = THIS_FOLDER.parent                      # rag_chatbot
PROJECT_FOLDER = RAG_FOLDER.parent                   # Tech_Nova_Solutions (where .env is)

MODEL_NAME = "gemini-3.5-flash-lite"                 # check aistudio.google.com/docs/models

NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."


# ---------------------------------------------------------------
# Use the retriever from Step 5
# ---------------------------------------------------------------
sys.path.append(str(RAG_FOLDER / "Step_5_Retriever"))   # tell Python where retriever.py is
from retriever import retrieve, build_context            # noqa: E402


# ---------------------------------------------------------------
# Load the Gemini API key from the .env file
# ---------------------------------------------------------------
load_dotenv(PROJECT_FOLDER / ".env")
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError(f"GEMINI_API_KEY not found. Put it in {PROJECT_FOLDER / '.env'}")

client = genai.Client(api_key=api_key)


# ---------------------------------------------------------------
# The instructions for the LLM
# ---------------------------------------------------------------
SYSTEM_PROMPT = f"""You are the TechNova HR assistant. You answer employee questions about TechNova company policies.

Rules:
1. Answer ONLY with information from the sources given to you. Do not use outside knowledge.
2. If the sources do not contain the answer, reply exactly: "{NO_ANSWER}" Do not guess.
3. Some sources are current rules (version 4.0, effective 1 April 2026) and some are old, archived rules (version 3.0, 2025). Give the current rule, unless the user asks about the old one.
4. After each fact, add the source number in square brackets, like [Source 1].
5. Keep the answer short and clear: a few sentences or a short list."""


# ---------------------------------------------------------------
# Step A: question -> answer (+ the chunks that were used)
# ---------------------------------------------------------------
def ask(question):
    found = retrieve(question)
    if not found:
        return NO_ANSWER, []

    context = build_context(found)
    user_message = f"Sources:\n\n{context}\n\nQuestion: {question}"

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    answer = response.text
    return answer, found


# ---------------------------------------------------------------
# Step B: print the answer and the sources
# ---------------------------------------------------------------
def show_answer(answer, found):
    print("\nAnswer:")
    print(answer)
    if found:
        print("\nSources:")
        for i, chunk in enumerate(found, start=1):
            print(f"  [Source {i}] {chunk['source']}, page {chunk['page']}  (score {chunk['score']})")


# ---------------------------------------------------------------
# Chat: type questions, press Enter on an empty line to stop
# ---------------------------------------------------------------
if __name__ == "__main__":
    print(f"TechNova HR assistant (model: {MODEL_NAME})")
    while True:
        question = input("\nYour question (or press Enter to quit): ").strip()
        if question == "":
            break
        answer, found = ask(question)
        show_answer(answer, found)
```

### How to run it

```bash
cd rag_chatbot\Step_6_Generation
..\..\ragenv\Scripts\python.exe generator.py
```

```
Loading embedding model and database...
Ready. 419 chunks in the database.
TechNova HR assistant (model: gemini-3.5-flash-lite)

Your question (or press Enter to quit): How many weeks of maternity leave do I get?
...
```

> **What I tested (without your key):** loading `.env` (and the clear error when it's missing), importing the Step 5 retriever from this folder, sending the rules as the system instruction plus the sources and question as contents, and the "no match" path for *"capital of France"*, which does **not** call Gemini. The **real Gemini call** needs your key, so run section 4.2 first to confirm it works.

---

## 7. Common errors and fixes

| Error message (or part of it) | Cause | Fix |
|---|---|---|
| `GEMINI_API_KEY not found` / `Key found? False` | `.env` is missing, misnamed or in the wrong folder | Must be `Tech_Nova_Solutions\.env`. Check it's not `.env.txt` |
| `400` / `API key not valid` | Key copied wrongly, or deleted | No spaces or quotes in `.env`. Create a new key if needed |
| `404` / `model ... is not found` | The model name changed or was shut down | Check aistudio.google.com/docs/models, run `client.models.list()`, update `MODEL_NAME` |
| `429` / `RESOURCE_EXHAUSTED` | Too many questions too fast, or the daily limit was reached | Wait a minute (or until the next day). Check aistudio.google.com/rate-limit |
| `ModuleNotFoundError: No module named 'retriever'` | `retriever.py` doesn't exist, or the path is wrong | Create it from the Step 5 guide, section 7 |
| `ModuleNotFoundError: No module named 'google'` | Library not installed in **ragenv**, or kernel not restarted | Install `google-genai` into ragenv (section 2.3), then restart the kernel |
| Warning: *"Both GOOGLE_API_KEY and GEMINI_API_KEY are set"* | Two keys on your computer | Harmless here: we pass the key from `.env` directly with `api_key=...` |

---

## 8. What this simple version does NOT handle yet

You now have a **complete, working RAG chatbot**. 🎉 From here, every improvement makes it **better**, and you have a **test set** (Step 5) to measure whether each change helps.

| # | Improvement | Fixes |
|---|---|---|
| 1 | **`version` label in metadata** (Step 1) | Old vs new rules, properly. Then filter with `where={"version": "current"}` |
| 2 | **Ingest DOCX and Excel files** (Step 1) | The laptop, notice period and salary-structure questions |
| 3 | **Conversation memory** | Follow-up questions like *"and for adoption?"*. Right now every question is on its own |
| 4 | **Streaming** | Show the answer word by word as it's written, instead of waiting |
| 5 | **A web interface** (e.g. Streamlit) | A chat window in the browser instead of the terminal |
| 6 | **Answer evaluation** | Test not only *which chunks* were found (Step 5), but whether the **final answer** is correct |

> **Suggested order:** 1 → 2 → 5. Fixing the **data** (1 and 2) improves answers the most, and a web interface (5) makes it feel like a real product.

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Generation** | The LLM writing an answer. The "G" in RAG. |
| **LLM** | Large Language Model: an AI that reads and writes text. |
| **Gemini** | Google's family of LLMs. We use `gemini-3.5-flash-lite`. |
| **API key** | Your secret password for using an API. Keep it in `.env`, never in code. |
| **`.env` file** | A small file of secrets on your laptop, read by `python-dotenv`. |
| **Prompt** | Everything we send to the LLM: rules + sources + question. |
| **System instruction** | The rules / job description for the LLM. |
| **Contents** | The message we send: here, the sources + the question. |
| **Hallucination** | When an LLM confidently makes something up. Rules 1 and 2 fight this. |
| **Citation** | `[Source 2]`: points to where a fact came from, so it can be checked. |
| **Rate limit** | The maximum number of requests or tokens you may use per minute or day. |
| **Token** | A piece of a word. LLMs count text (and limits and costs) in tokens. |

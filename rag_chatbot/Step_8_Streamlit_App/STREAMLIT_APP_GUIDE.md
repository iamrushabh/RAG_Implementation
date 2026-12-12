# Step 8: A Web App with Sources and Evaluation (Streamlit)

Steps 1 to 6 built a chatbot that runs in the **terminal**. In this step we put it in the **browser**, with two pages:

| Page | What it does |
|---|---|
| 💬 **Chat** | Ask questions. Every answer shows **which documents** it came from and the **exact chunks** the LLM read |
| 📊 **Evaluation** | Runs a test set and shows **scores** for retrieval and for the answers |

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ✅ 5. RETRIEVER ──► ✅ 6. GENERATION ──► ⏭️ 8. WEB APP
                                                                                                    (Step 7 comes later: it improves the data, this app then measures the gain)
```

---

## 1. The files

```
Step_8_Streamlit_App/
├── rag_engine.py        retrieve + generate + find citations (same logic as Steps 5 and 6)
├── evaluation.py        the metrics (also runs on its own in the terminal)
├── test_set.json        28 questions with known answers (same as the Step 7 guide)
├── app.py               the Streamlit web app
└── eval_results.json    created when you run an evaluation
```

**Why split it into files?** `app.py` only draws the screen. The RAG logic lives in `rag_engine.py`, so the **chat and the evaluation use exactly the same pipeline**. When you finish Step 7, you change **only the SETTINGS block** at the top of `rag_engine.py` (for example the new database folder), and the whole app uses the new version.

---

## 2. Install and run

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install streamlit
ragenv\Scripts\streamlit.exe run rag_chatbot\Step_8_Streamlit_App\app.py
```

Your browser opens at `http://localhost:8501`. The first load takes a few seconds (embedding model plus database). After that it's fast because of `@st.cache_resource`.

You still need `GEMINI_API_KEY` in the `.env` file (Step 6).

---

## 3. How the answer shows its sources

This is how ChatGPT search, Perplexity and Copilot show sources, and it's the industry pattern:

1. **Inline citations in the answer:** `26 weeks of paid maternity leave [Source 1]`
2. **A short "Sources" list:** only the documents the answer **actually cited**, with file name and page
3. **A "Retrieved chunks" panel** (click to open): **every** chunk the retriever found, with:
   - file, page, category and `chunk_id`
   - **similarity score** (how close the chunk is to the question)
   - ✅ **Cited in answer** or ⚪ **Retrieved, not cited**
   - the full chunk text

**How do we know which chunks were used?** The prompt tells the LLM to write `[Source N]` after every fact. `find_citations()` in `rag_engine.py` reads those numbers back out of the answer:

```python
def find_citations(answer):
    """'... 26 weeks [Source 1, Source 3]' -> {1, 3}.  Also handles [Source 1, 2]."""
    cited = set()
    for group in re.findall(r"\[([^\]]*Source[^\]]*)\]", answer, flags=re.IGNORECASE):
        cited.update(int(n) for n in re.findall(r"\d+", group))
    return cited
```

> **Why show the chunks that were *not* cited?** For debugging. If the right chunk was retrieved but not cited, the problem is the **LLM/prompt**. If the right chunk was never retrieved, the problem is **retrieval** (Step 7). This one panel tells you which half to fix.

The **sidebar sliders** (top-K and minimum score) change retrieval live, so you can see the effect immediately.

---

## 4. The evaluation page

A RAG system can fail in **two places**, so we measure both.

### Retrieval: did we find the right chunks? (free, no LLM)

| Metric | Plain meaning |
|---|---|
| **Hit rate @K** | How often a top-K chunk from the right file **contains the expected fact** |
| **MRR** | **How high** the right chunk is ranked: 1st = 1.0, 2nd = 0.5, 3rd = 0.33, not found = 0, then averaged |
| **Context precision** | Share of retrieved chunks that come from the expected file(s) (less noise = better) |

### Generation: is the answer good?

| Metric | How | Catches |
|---|---|---|
| **Correct (text check)** | Answer contains the expected text, e.g. `26 weeks` | Wrong facts (strict, free) |
| **Correct (LLM judge)** | Gemini grades it, different wording allowed | "eighteen days" vs "18 days" |
| **Faithfulness** | Judge: is **every claim** supported by the retrieved chunks? | **Hallucination** |
| **Answer relevance** | Judge: does it actually answer the question? | Off-topic answers |
| **Citation rate** | Answer has a valid `[Source N]` | Answers without proof |
| **Honest refusals** | Off-topic questions → "I could not find this..." | Made-up answers |

> **Faithfulness + Answer relevance + Context precision** are known as the **"RAG triad"**. Tools like **RAGAS** and **TruLens** measure the same ideas. We do it in ~150 lines so you can see exactly how it works. A **single judge call** per question returns all three judge checks as JSON, to save API quota.

### Using it

1. Pick the question types (fewer types = fewer API calls)
2. Click **▶️ Run evaluation**
3. Read the score cards, then the **"By question type"** table: it shows **where** the system is weak
4. Pick a question in **"Inspect one question"** to see the answer, the expected fact, the chunks and the judge's reason
5. **Download CSV** to keep a record of each run

Results are saved to `eval_results.json`, so they're still there when you reopen the app.

You can also run it **without the app**:

```bash
cd rag_chatbot\Step_8_Streamlit_App
..\..\ragenv\Scripts\python.exe evaluation.py
```

### Rate limits

The free Gemini key allows about **15 calls per minute**. A full run is about 50 calls. The default 5-second pause keeps you under the limit. If you still hit a `429`, the code **waits 60 seconds and retries** automatically.

---

## 5. What to expect right now (before Step 7)

The current database only has the **PDF** files. So:

- `docx` questions (notice period, WFH, laptop...) will **fail**. That's expected: the data isn't there yet
- Some `table` and `old_version` questions will fail too

**That's the point of measuring now.** Run a full evaluation, **download the CSV** and keep it as your **baseline**. After Step 7, point `DB_FOLDER` in `rag_engine.py` to the new database, run again and compare.

> **Tested while building:** chat with a real Gemini call (cited answer plus chunk panel), a refusal ("pet dog" → "I could not find this..."), and an evaluation of 14 questions. Partial results at that point: Hit rate 64%, Faithfulness 100%, Correct (judge) 64%. The misses were mostly the `docx` questions, as expected.

---

## 6. Common errors

| Error | Fix |
|---|---|
| `Could not start the assistant: ... does not exist` | Run Step 4 first (the `chroma_db` folder must exist) |
| `GEMINI_API_KEY not found` | Put it in `Tech_Nova_Solutions\.env` |
| `429 RESOURCE_EXHAUSTED` | Free-tier limit. Increase the pause, or just wait (it retries) |
| `streamlit` is not recognized | Use the full path: `ragenv\Scripts\streamlit.exe` |
| Port already in use | `streamlit run app.py --server.port 8502` |

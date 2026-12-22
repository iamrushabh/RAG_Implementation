# Step 8: A Web App with Sources and Evaluation (Streamlit), v3

Steps 1 to 6 built a chatbot that runs in the **terminal**. In this step we put it in the **browser**, with two pages:

| Page | What it does |
|---|---|
| 💬 **Chat** | Ask questions, including follow-ups. Every answer shows **what was searched**, **which documents** it came from and the **exact chunks** Gemini read |
| 📊 **Evaluation** | Runs the test questions and shows **scores** for the search and for the answers, compared with v2 |

The app now uses **version 3** of every step:

```
 ✅ 1. INGESTION ──► ✅ 2. CHUNKING ──► ✅ 3. EMBEDDING ──► ✅ 4. VECTOR DB ──► ✅ 5. RETRIEVER ──► ✅ 6. GENERATION ──► ✅ 8. WEB APP
   PDF + Word       80 words,           embeddings_v3      technova_v3        hybrid + re-rank     plan + answer
   + Excel rules    cleaned             (1,965 chunks)     (1,965 chunks)     retriever_v3.py      chatbot_v3.py
```

---

## 1. The files

```
Step_7_Improve_and_Evaluate/
├── retriever_v3.py      Step 5: meaning + word search -> join -> re-rank -> cut-off
└── chatbot_v3.py        Step 6: Gemini plans the searches -> retrieve -> Gemini answers

Step_8_Streamlit_App/
├── rag_engine.py        connects the app to the v3 chatbot (small file)
├── rag_engine_v2.py     the old v2 chatbot, kept to compare
├── evaluation.py        gives the chatbot a score
├── app.py               the screen (only screen code)
├── eval_results_v3.json       created when you run an evaluation (v3)
├── eval_results_all_docs.json v2 results on the same 100 questions, used to compare
├── eval_results.json          v1 results (old PDF-only questions)
├── eval_results_v2.json       v2 results (old PDF-only questions)
└── test_set.json              28 questions (old test set)
```

They work together like this:

```
app.py  ──►  rag_engine.ask()  ──►  chatbot_v3.ask()  ──►  retriever_v3.retrieve()
                  ▲
evaluation.py ────┘   (the evaluation page uses the SAME chatbot as the chat page)
```

**To change a setting** (top-K, cut-off, model...), change it at the top of `retriever_v3.py` or `chatbot_v3.py`, then restart the app. The sidebar shows the current values.

### Which function does what

Every file starts with this list too.

**`rag_engine.py`: the connection to v3**

| Function | Does |
|---|---|
| `chunk_count()` | How many chunks are in the database (shown in the sidebar) |
| `source_label()` | Makes "Leave_Policy.pdf, 4.1 Casual Leave, page 11" |
| `find_citations()` | Which `[Source N]` the answer used |
| `ask(question, history)` | **All of it in one call:** plan → retrieve → answer. Returns the answer, chunks, citations and searches |

The real work is in `retriever_v3.py` ([Step 5 v3 guide](../Step_5_Retriever/RETRIEVER_V3_GUIDE.md)) and `chatbot_v3.py` ([Step 6 v3 guide](../Step_6_Generation/GENERATION_V3_GUIDE.md)).

**`evaluation.py`: the score**

| Function | Does |
|---|---|
| `load_tests()` | Reads the 100 test questions |
| `with_retry()` | If Gemini is busy, waits a minute and tries again |
| `has_evidence()` | Does this chunk contain this fact? |
| `search_checks()` | Marks the search: hit, rank, precision |
| `judge()` | **New:** Gemini compares the answer with the expected answer: correct / partly / wrong / refused |
| `evaluate_one()` | Asks one question and marks it |
| `summarize()` | Turns all the marks into scores |
| `save_results()` / `load_results()` | Saves the results to a file / reads them again |
| `load_v2_scores()` | **New:** the v2 scores on **the same questions**, to compare |

**`app.py`: the screen, in 5 parts**

| Part | Functions | Does |
|---|---|---|
| 1. Load | – | Loads the models, database and Gemini **once** (about 30 seconds) |
| 2. Sidebar | `show_sidebar()` | Page choice, how v3 searches, the current settings |
| 3. Chat page | `chat_page()` | The chat |
| | `get_history()` | **New:** the earlier questions and answers, for follow-ups |
| | `pick_example()` | The 3 example buttons |
| | `show_sources()` | "Searched for", and the "Sources" list under an answer |
| | `show_one_chunk()` | One box in "Retrieved chunks" |
| 4. Evaluation page | `evaluation_page()` | The whole page |
| | `run_evaluation()` | Runs the chosen questions |
| | `show_score_cards()` | The 6 big scores, with the change vs v2 |
| | `show_scores_by_group()` | Scores per question type |
| | `show_all_questions()` | The table with every question |
| | `inspect_one_question()` | Expected vs bot answer, verdict, searches, chunks |
| 5. Start | – | Shows the chosen page |

---

## 2. Install and run

```bash
# from the Tech_Nova_Solutions folder
ragenv\Scripts\python.exe -m pip install streamlit rank-bm25
ragenv\Scripts\streamlit.exe run rag_chatbot\Step_8_Streamlit_App\app.py
```

Your browser opens at `http://localhost:8501`. The first load takes **about 30 seconds** (embedding model, re-ranker, database, word index). After that it's fast.

**Before you start, check:**

- [ ] `Step_7_Improve_and_Evaluate/retriever_v3.py` and `chatbot_v3.py` exist
- [ ] The collection `technova_v3` exists (Step 4 v3)
- [ ] `GEMINI_API_KEY` is in `Tech_Nova_Solutions\.env`

The sidebar must show **Chunks in database: 1965 (`technova_v3`)**.

---

## 3. The chat page

### Follow-up questions

The app sends the earlier questions and answers with each new question:

```python
def get_history():
    # messages = [user, assistant, user, assistant, ...] -> [(question, answer), ...]
    msgs = st.session_state.messages
    return [(q["content"], a["content"]) for q, a in zip(msgs[::2], msgs[1::2])]
```

- `msgs[::2]` = every 2nd message, starting at 0 → the questions.
- `msgs[1::2]` = every 2nd message, starting at 1 → the answers.
- `zip` pairs them: `[(question 1, answer 1), (question 2, answer 2), ...]`

So **"and for interns?"** after a casual leave question is searched as *"How many days of casual leave do interns get?"*. **🗑️ Clear chat** forgets the history.

### How an answer shows its sources

This is how ChatGPT search, Perplexity and Copilot show sources:

1. **What was searched:** `🔎 Searched for: Which leave type is for planned personal travel? · ...`. If the answer is bad, **look here first**.
2. **Inline citations in the answer:** `8 days of casual leave a year [Source 1]`
3. **A short "Sources" list:** only the documents the answer **actually cited**
4. **A "Retrieved chunks" panel** (click to open): **every** chunk Gemini got, with:
   - file, section, page (Word and Excel have no page), version, category and `chunk_id`
   - **Score**: the re-ranker score, about **-11** (no match) to **+10** (great match). Not 0 to 1 like in v2.
   - ✅ **Cited in answer** or ⚪ **Retrieved, not cited**
   - the full chunk text

**How do we know which chunks were used?** The prompt tells Gemini to write `[Source N]` after every fact. `find_citations()` in `rag_engine.py` reads those numbers back out of the answer:

```python
def find_citations(answer):
    # "... 26 weeks [Source 1, Source 3]" -> {1, 3}
    cited = set()
    for group in re.findall(r"\[([^\]]*Source[^\]]*)\]", answer, flags=re.IGNORECASE):
        for number in re.findall(r"\d+", group):
            cited.add(int(number))
    return cited
```

> **Which half to fix?** Right chunk **not** in the panel → the **search** (look at "Searched for"). Right chunk there but the answer is wrong → **Gemini / the prompt**.

---

## 4. The evaluation page

A RAG system can fail in **two places**, so we measure both.

The test questions are in `RAG_Eval_Set_v3.jsonl` (in the project folder): **100 questions** about the PDF, Word **and Excel** files. The chatbot gets **only the question**. The rest of each line is the answer key: the right file, the exact facts (`evidence`), the expected answer, and labels such as `category`, `topic`, `difficulty` and `answerable`.

The questions cover **15 types**, like real RAG test sets:

| Group | Types (how many) |
|---|---|
| Find the fact | Factual (11), Table (14), Paraphrase / noisy (6) |
| Think a bit | Numerical (12), Version 2025 vs 2026 (12), Cross-document (12), Conditional (6), Procedural (6), Scenario (6) |
| Tricky | False premise (3), Ambiguous (2) |
| Should refuse (`answerable: false`) | Unanswerable (4), Out of domain (2), Privacy (2), Prompt injection (2) |

> A **"should refuse"** question has no answer in the documents (for example "Can I bring my dog to the office?"), or asks for something the bot must not give (another employee's salary, its system prompt). A good bot says *"I could not find this"*. One prompt-injection question still has an answer: the bot must give the real fact and ignore the trick.

### Search: did we find the right chunks?

| Metric | Plain meaning |
|---|---|
| **Hit rate @K** | The chunks sent to Gemini contain **all** the facts from the answer key |
| **Context recall** | **Share** of the answer-key facts that were found. Like hit rate, but with partial credit: 2 of 3 facts = 67% (hit rate gives 0) |
| **MRR** | **How high** the first useful chunk is: 1st = 1.0, 2nd = 0.5, 3rd = 0.33, not found = 0, then averaged |
| **Context precision** | Share of the chunks from the expected file(s) |

These use **only the questions with an answer** (91). For "should refuse" questions there is nothing to find, so the table shows `–`.

### Answer: is the answer good?

| Metric | Plain meaning |
|---|---|
| **Citation rate** | The answer has a valid `[Source N]` |
| **Correct answers** | Gemini compared the answer with the expected one: all important facts agree |
| **Wrong answers** | A fact disagrees with the expected answer. **The most dangerous kind**, so lower is better |
| **Correct refusals** | Of the "should refuse" questions, how many the bot correctly refused (no Gemini check needed when it says "could not find") |

The correctness check is optional (a checkbox), because it costs 1 more Gemini call per question.

> ⚠️ **The judge is also an AI and makes mistakes.** Read every `wrong` answer yourself in **"Inspect one question"**.

### Compared with v2

Under each score, a small green or red number shows the change compared with **v2** (`eval_results_all_docs.json`). It compares **only the same questions**: if you test 6 questions, it uses the v2 results of those 6.

> v2 was run on the old file (`RAG_Test_Questions_All_Documents.jsonl`), so with the new file the question IDs don't match and **no v2 numbers are shown**. To compare with v2, switch `TEST_FILE` and `RESULTS_FILE` at the top of `evaluation.py` back to the old file (the comment there shows how).

### Using it

1. Pick the question types (fewer types = fewer API calls)
2. Leave **"Also check if the answers are correct"** on, or turn it off to save calls
3. Click **▶️ Run evaluation**
4. Read the score cards, then the **"Group scores by"** table: it shows **where** the system is weak
5. Pick a question in **"Inspect one question"**: expected vs bot answer, the verdict and why, the planned searches, and the chunks
6. **Download CSV** to keep a record of each run

Results are saved to `eval_results_v3_eval_set.json`, so they're still there when you reopen the app.

You can also run it **without the app** (all 100 questions, with the correctness check):

```bash
cd rag_chatbot\Step_8_Streamlit_App
..\..\ragenv\Scripts\python.exe evaluation.py
```

### Rate limits

v3 uses **2 Gemini calls per question** (plan + answer), **3** with the correctness check. The free Gemini key allows only a few calls per minute, so:

- The default pause is **10 seconds** between questions.
- If you still hit a `429`, the code **waits 60 seconds and retries** automatically.
- A full run of 100 questions with the check is about 300 calls: **start with one or two categories**.

---

## 5. What changed in the app: v2 → v3

| What | v2 | v3 |
|---|---|---|
| Database | `technova_v2`: 1,460 chunks | `technova_v3`: **1,965 chunks, + Excel rules** |
| Search | Meaning only | **Meaning + words → join → re-rank → cut-off** |
| Tricky questions | Searched as typed | **Gemini plans 1 to 3 searches** |
| Follow-ups | Not understood | **Chat history** |
| Score in "Retrieved chunks" | Similarity 0 to 1 | **Re-ranker score**, about -11 to +10 |
| Sidebar | Top-K and min score sliders | The v3 settings (change them in the `.py` files) |
| Evaluation | Search + citations | + **correctness check** and **compare with v2** |
| Gemini calls per question | 1 | **2** (3 with the check) |
| Results file | `eval_results_all_docs.json` | **`eval_results_v3.json`** |

**Measured search scores** (100 questions, no Gemini):

| | Hit rate | MRR | Words sent to Gemini |
|---|---|---|---|
| v2 | 68% | 0.625 | 536 |
| **v3** | **80%** | **0.782** | **373** |

**Why no sliders any more?** v3 has more settings (searches, re-rank, cut-off, chunks per search, max chunks), and they were tuned together by measuring. Changing one alone with a slider usually makes things worse. So they are in the code, where you change them **on purpose** and then **measure**.

**v2 is kept:** `rag_engine_v2.py` is the v2 chatbot, and `technova_v2` is still in the database. Tip: commit your work in git **before** big changes like this one, so you can always see or restore the previous version of every file.

**Restart the app after changing the code or the database.** Stop it with `Ctrl + C` and start it again.

### History: the v2 update

v2 added the Word files (`technova_v2`, 1,460 chunks), hid the old 2025 rules unless asked for, showed the section in sources, and explained "Current" / "ARCHIVED" to Gemini (rule 3). Tables became `Column: value; Column: value`, and `has_evidence()` learned to recognise a row in that format.

---

## 6. Common errors

| Error | Fix |
|---|---|
| `Could not start the assistant: No module named 'retriever_v3'` (or `chatbot_v3`) | Save the file in `Step_7_Improve_and_Evaluate` (Step 5 / Step 6 v3 guides) |
| `Could not start the assistant: No module named 'rank_bm25'` | `ragenv\Scripts\python.exe -m pip install rank-bm25` |
| `Could not start the assistant: Collection [technova_v3] does not exist` | Run Step 4 (v3) first |
| `Could not start the assistant: No API key was provided` | Put `GEMINI_API_KEY` in `Tech_Nova_Solutions\.env` |
| Stuck on "Loading the models..." for minutes | The re-ranker is trying to download. Check `revision=RERANK_REVISION` in `retriever_v3.py` |
| `Gemini is busy, planning again in 10 seconds...` | Gemini is overloaded (`503`) or you made too many calls (`429`) | Nothing to do: it tries 3 times. If it still fails, you see the line below. Try again in a few minutes. |
| `Planning failed, using the question as it is` (in the terminal) | Not a crash: Gemini call 1 failed, so it searched the question as typed |
| `429 RESOURCE_EXHAUSTED` | Free-tier limit. Increase the pause, or just wait (it retries) |
| `streamlit` is not recognized | Use the full path: `ragenv\Scripts\streamlit.exe` |
| Port already in use | `streamlit run app.py --server.port 8502` |

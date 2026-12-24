"""
TECHNOVA HR ASSISTANT (v3): the web app (only screen code here, the chatbot is in rag_engine.py)

Parts of this file:
    PART 1  load the chatbot (once)
    PART 2  sidebar           show_sidebar()
    PART 3  chat page         show_one_chunk(), show_sources(), pick_example(), get_history(), chat_page()
    PART 4  evaluation page   run_evaluation(), show_score_cards(), show_scores_by_group(),
                              show_all_questions(), inspect_one_question(), evaluation_page()
    PART 5  start the right page

Run it (from the Tech_Nova_Solutions folder):
    ragenv\\Scripts\\streamlit.exe run rag_chatbot\\Step_8_Streamlit_App\\app.py
"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="TechNova HR Assistant", page_icon="💼", layout="wide")


# ===============================================================
# PART 1: LOAD (the first time takes about 30 seconds, then Python keeps it in memory)
# ===============================================================
with st.spinner("Loading the models, the database and Gemini (about 30 seconds the first time)..."):
    try:
        import evaluation as ev                   # noqa: E402
        import rag_engine as rag                  # noqa: E402
    except Exception as e:                        # no database, no API key, missing file...
        st.error(f"Could not start the assistant: {e}")
        st.stop()


def safe_md(text):
    return text.replace("$", "\\$")           # Streamlit reads "$...$" as a maths formula


# ===============================================================
# PART 2: SIDEBAR
# ===============================================================
def show_sidebar():
    with st.sidebar:
        st.title("💼 TechNova HR")
        page = st.radio("Page", ["💬 Chat", "📊 Evaluation"], label_visibility="collapsed")

        st.divider()
        st.subheader("How it searches (v3)")
        st.caption("1. Gemini plans 1 to 3 searches  \n"
                   "2. Meaning search + word search  \n"
                   "3. Re-rank, drop weak chunks  \n"
                   "4. Gemini answers with sources")
        st.caption(f"Chunks per search: **{rag.TOP_K}** · max in total: **{rag.MAX_CHUNKS}**  \n"
                   f"Drop chunks with score below: **{rag.MIN_RERANK_SCORE}**  \n"
                   f"Chunks in database: **{rag.chunk_count()}** (`{rag.COLLECTION_NAME}`)  \n"
                   f"LLM: `{rag.LLM_MODEL}`  \nEmbeddings: `{rag.EMBEDDING_MODEL}`  \n"
                   f"Re-ranker: `{rag.RERANK_MODEL}`")
        st.caption("To change the settings, edit `retriever_v3.py` and `chatbot_v3.py`, then restart.")

        if page == "💬 Chat" and st.button("🗑️ Clear chat", width="stretch"):
            st.session_state.messages = []

    return page


# ===============================================================
# PART 3: CHAT PAGE
# ===============================================================
def show_one_chunk(number, chunk, is_cited):
    with st.container(border=True):
        left, right = st.columns([4, 1])

        version = "🕰️ ARCHIVED (old 2025 rule)" if chunk["version"] == "archived" else chunk["version"]
        left.markdown(f"**[Source {number}]** {safe_md(rag.source_label(chunk))}  \n"
                      f"<small>{version} · {chunk['category']} · `{chunk['chunk_id']}`</small>",
                      unsafe_allow_html=True)

        right.metric("Score", f"{chunk['score']:.2f}",
                     help="Re-ranker score: about -11 = no match, +10 = great match.")
        right.caption("✅ Cited in answer" if is_cited else "⚪ Retrieved, not cited")

        st.code(chunk["text"], language=None, wrap_lines=True)


def show_sources(chunks, cited, searches):
    st.caption("🔎 Searched for: " + " · ".join(f"*{safe_md(s)}*" for s in searches))

    # 1. Short list of the documents the answer used
    labels = []
    for n in sorted(cited):
        label = f"📄 **[{n}]** {safe_md(rag.source_label(chunks[n - 1]))}"
        if label not in labels:
            labels.append(label)
    if labels:
        st.markdown("**Sources:**  \n" + "  \n".join(labels))
    else:
        st.caption("⚠️ The answer did not cite any source.")

    # 2. Every chunk that was found (click to open)
    with st.expander(f"🔍 Retrieved chunks: {len(chunks)} retrieved, {len(cited)} cited in the answer"):
        for number, chunk in enumerate(chunks, start=1):
            show_one_chunk(number, chunk, number in cited)


def pick_example():
    st.markdown("**Try one of these:**")
    examples = ["Is Makar Sankranti a holiday in Pune?",
                "I want to visit Elephanta Caves for 5 days. What kind of leave should I apply for?",
                "What was the paternity leave in the old 2025 policy?"]
    for column, question in zip(st.columns(len(examples)), examples):
        if column.button(question, width="stretch"):
            return question
    st.caption("💡 Follow-up questions work too, for example *and for interns?*")
    return None


def get_history():
    # messages = [user, assistant, user, assistant, ...] -> [(question, answer), ...]
    msgs = st.session_state.messages
    return [(q["content"], a["content"]) for q, a in zip(msgs[::2], msgs[1::2])]


def chat_page():
    st.title("💬 Ask about TechNova policies")
    st.caption("Answers come only from the company policy documents, with the source for every fact.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 1. Show the chat so far
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(safe_md(msg["content"]))
            if msg["role"] == "assistant":
                show_sources(msg["chunks"], msg["cited"], msg["searches"])

    # 2. Get a question: typed, or an example button (only when the chat is empty)
    example = None
    examples_box = st.empty()
    if not st.session_state.messages:
        with examples_box.container():
            example = pick_example()

    question = st.chat_input("Ask a question about leave, payroll, holidays, benefits, IT...") or example
    if not question:
        return
    examples_box.empty()

    history = get_history()                          # the chat BEFORE this question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(safe_md(question))

    # 3. Answer it
    with st.chat_message("assistant"):
        with st.spinner("Planning the searches, searching the policies, writing the answer..."):
            try:
                result = rag.ask(question, history)
            except Exception as e:
                if "per day" in str(e).lower():
                    st.error("🚫 The Gemini free daily limit is used up. It resets after midnight US Pacific "
                             "time (about 1:30 PM in India). Or use a paid key / another model.")
                else:
                    st.error(f"The LLM call failed: {e}")
                st.session_state.messages.pop()          # remove the unanswered question
                return
        st.markdown(safe_md(result["answer"]))
        show_sources(result["chunks"], result["cited"], result["searches"])

    st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                      "chunks": result["chunks"], "cited": result["cited"],
                                      "searches": result["searches"]})


# ===============================================================
# PART 4: EVALUATION PAGE
# ===============================================================
METRIC_HELP = {
    "Hit rate @K": "Questions where the retrieved chunks contain ALL the facts from the answer key.",
    "Context recall": "Share of the answer-key facts found in the retrieved chunks (partial credit: 2 of 3 facts = 67%).",
    "MRR": "1.0 = the first useful chunk is always in 1st place, 0.5 = usually 2nd.",
    "Context precision": "Share of retrieved chunks that come from the expected file(s).",
    "Citation rate": "The answer contains at least one valid [Source N].",
    "Correct answers": "Gemini compared the answer with the expected answer: all important facts agree.",
    "Wrong answers": "A fact in the answer disagrees with the expected answer. The most dangerous kind.",
    "Correct refusals": "Questions NOT covered by the documents (or unsafe ones) where the bot correctly refused.",
}


def run_evaluation(tests, pause, check_answers):
    rows = []
    bar = st.progress(0.0, text="Starting...")
    for i, test in enumerate(tests, start=1):
        bar.progress((i - 1) / len(tests), text=f"{i}/{len(tests)}: {test['question']} "
                     "(if Gemini is busy, it waits a minute and continues)")
        try:
            rows.append(ev.evaluate_one(test, pause, check_answers))
        except Exception as e:
            st.error(f"Stopped at {test['id']}: {e}")
            break
    bar.empty()

    if rows:                                              # save what we have, even if it stopped early
        ev.save_results(rows, ev.current_settings())
        st.success(f"Evaluated {len(rows)} questions. Results saved to {ev.RESULTS_FILE.name}.")


def show_score_cards(data, v2_scores):
    scores = data["summary"]
    test_file = data.get("test_file", "not saved (older run)")
    settings = " · ".join(f"{k} {v}" for k, v in data["settings"].items())
    st.caption(f"Last run: **{data['run_at']}** · questions from **{test_file}** · "
               f"{len(data['rows'])} questions · {settings}")
    if v2_scores:
        st.caption("The small numbers show the change compared with **v2** on the same questions.")

    def card(column, name):
        value = scores.get(name)
        if value is None:
            column.metric(name, "–", help=METRIC_HELP[name])
            return
        old = (v2_scores or {}).get(name)
        if name == "MRR":
            text, delta = f"{value:.3f}", (f"{value - old:+.3f}" if old is not None else None)
        else:
            text, delta = f"{value:.0f}%", (f"{value - old:+.0f}%" if old is not None else None)
        column.metric(name, text, delta, help=METRIC_HELP[name],
                      delta_color="inverse" if name == "Wrong answers" else "normal")

    st.subheader("🔎 Search")
    for column, name in zip(st.columns(4), ["Hit rate @K", "Context recall", "MRR", "Context precision"]):
        card(column, name)

    st.subheader("✍️ Answer")
    for column, name in zip(st.columns(4), ["Citation rate", "Correct answers", "Wrong answers", "Correct refusals"]):
        card(column, name)
    st.caption("Search scores and citation rate use only the questions that have an answer in the documents.")
    st.caption("⚠️ The correctness check is also done by an AI. Read the *wrong* answers yourself below.")


def show_scores_by_group(rows):
    options = [c for c in ["category", "topic", "difficulty"] if c in rows and rows[c].astype(bool).any()]
    group_by = st.radio("Group scores by", options, horizontal=True,
                        help="category = the type of question, topic = the policy area")
    table = rows.copy()
    table["hit"] = pd.to_numeric(table["hit"], errors="coerce")       # "should refuse" questions have no hit
    if "answerable" in table:                                          # ...and no sources to cite
        table["cited"] = table["cited"].where(table["answerable"].fillna(True).astype(bool))
    table["cited"] = pd.to_numeric(table["cited"], errors="coerce")
    columns = {"hit": "Hit rate %", "cited": "Cited %"}
    if "recall" in table:                                              # older result files have no recall
        table["recall"] = pd.to_numeric(table["recall"], errors="coerce")
        columns = {"hit": "Hit rate %", "recall": "Recall %", "cited": "Cited %"}
    if "verdict" in table:
        table["correct"] = table["verdict"] == "correct"
        columns["correct"] = "Correct %"
    result = table.groupby(group_by)[list(columns)].mean().mul(100).round(0)
    result.columns = list(columns.values())
    result.insert(0, "Questions", table.groupby(group_by).size())
    st.dataframe(result, width="stretch")


def show_all_questions(rows):
    st.subheader("🧾 All questions")
    table = rows.copy()
    if "answerable" in table:                                          # – = should refuse
        table["cited"] = table["cited"].where(table["answerable"].fillna(True).astype(bool))
    for column in ["hit", "cited"]:
        table[column] = table[column].map({True: "✅", False: "❌"}).fillna("–")
    columns = ["id", "category", "question", "expected", "answer", "hit", "rank", "cited"]
    if "recall" in table:                                              # share of facts found: 0.67 = 2 of 3
        table["recall"] = table["recall"].map(lambda x: "–" if pd.isna(x) else f"{x:.0%}")
        columns.insert(columns.index("hit") + 1, "recall")
    if "verdict" in table:
        columns.append("verdict")
    st.dataframe(table[columns], width="stretch", hide_index=True)
    st.download_button("⬇️ Download results (CSV)", rows.to_csv(index=False).encode("utf-8"),
                       "eval_results_v3.csv", "text/csv")


def inspect_one_question(rows):
    st.subheader("🔬 Inspect one question")
    chosen = st.selectbox("Question", rows["id"] + " · " + rows["question"])
    row = rows[rows["id"] == chosen.split(" · ")[0]].iloc[0]

    left, right = st.columns(2)
    with left:
        st.markdown("**Expected answer:**")
        st.success(safe_md(row["expected"]))
        st.markdown("**Bot answer:**")
        st.info(safe_md(row["answer"]))
        if "verdict" in row and isinstance(row["verdict"], str):
            st.markdown(f"**Verdict:** `{row['verdict']}`: {safe_md(str(row['reason']))}")
    with right:
        if "searches" in row and isinstance(row["searches"], list):
            st.markdown("**Searches Gemini planned:**")
            st.write(row["searches"])
        st.markdown("**Retrieved chunks (file, section, page, score):**")
        st.write(row["retrieved"] or "Nothing retrieved")
        if row.get("answerable", True) is False:
            st.caption("This question is NOT covered by the documents: the bot should refuse.")
        else:
            st.caption("All facts found? " + ("✅ yes" if row["hit"] else "❌ no: the problem is the search"))


def evaluation_page():
    st.title("📊 RAG evaluation")
    st.caption("The chatbot gets only the question. The answer key is used afterwards to mark the **search** "
               "and, if you want, to check if the **answer** is correct.")

    with st.expander("ℹ️ What do the scores mean?"):
        st.table(pd.DataFrame({"Score": METRIC_HELP.keys(), "Meaning": METRIC_HELP.values()}))

    # 1. Choose the questions and start
    tests = ev.load_tests()
    st.info(f"📄 Test questions: **{ev.TEST_FILE.name}** ({len(tests)} questions)  \n"
            f"💾 Results are saved to: **{ev.RESULTS_FILE.name}**  \n"
            f"To use another file, change `TEST_FILE` in evaluation.py and restart the app.")
    categories = sorted({t["category"] for t in tests})
    with st.form("run_eval"):
        left, right = st.columns([3, 1])
        chosen = left.multiselect("Categories to test", categories, default=categories)
        pause = right.number_input("Pause between questions (s)", 0, 60, 10,
                                   help="Free Gemini keys allow only a few calls per minute.")
        check_answers = st.checkbox("Also check if the answers are correct (1 more Gemini call per question)",
                                    value=True)
        selected = [t for t in tests if t["category"] in chosen]
        calls = len(selected) * (3 if check_answers else 2)
        st.caption(f"{len(selected)} questions · about {calls} Gemini calls (plan + answer"
                   f"{' + check' if check_answers else ''} per question)")
        start = st.form_submit_button("▶️ Run evaluation", type="primary")

    if start and selected:
        run_evaluation(selected, pause, check_answers)

    # 2. Show the last results
    data = ev.load_results()
    if not data:
        st.info("No v3 results yet. Click **Run evaluation** to make the first ones.")
        return

    rows = pd.DataFrame(data["rows"])
    show_score_cards(data, ev.load_v2_scores(set(rows["id"])))
    show_scores_by_group(rows)
    show_all_questions(rows)
    inspect_one_question(rows)


# ===============================================================
# PART 5: START
# ===============================================================
page = show_sidebar()
if page == "💬 Chat":
    chat_page()
else:
    evaluation_page()

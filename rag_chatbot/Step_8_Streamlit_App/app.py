"""
TechNova HR Assistant: Streamlit app
------------------------------------
Two pages (choose in the sidebar):
  Chat        - ask questions; every answer shows its citations and the exact chunks used
  Evaluation  - run the test set and see retrieval + answer quality scores

Run (from the Tech_Nova_Solutions folder):
    ragenv\\Scripts\\streamlit.exe run rag_chatbot\\Step_8_Streamlit_App\\app.py
"""
import pandas as pd
import streamlit as st

import evaluation as ev
import rag_engine as rag

st.set_page_config(page_title="TechNova HR Assistant", page_icon="💼", layout="wide")


# ---------------------------------------------------------------
# Load the heavy things ONCE (cached across reruns and users)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model and database...")
def load_retrieval():
    return rag.load_embedder(), rag.load_collection()


@st.cache_resource
def load_llm():
    return rag.load_llm()


try:
    embedder, collection = load_retrieval()
    llm = load_llm()
except Exception as e:                      # missing DB / missing key: show a clear message
    st.error(f"Could not start the assistant: {e}")
    st.stop()


def safe_md(text):
    """Stop '$' being read as a LaTeX formula in Streamlit markdown."""
    return text.replace("$", "\\$")


# ---------------------------------------------------------------
# Sidebar: page choice + settings
# ---------------------------------------------------------------
with st.sidebar:
    st.title("💼 TechNova HR")
    page = st.radio("Page", ["💬 Chat", "📊 Evaluation"], label_visibility="collapsed")

    st.divider()
    st.subheader("Retrieval settings")
    top_k = st.slider("Chunks to retrieve (top-K)", 1, 10, rag.TOP_K)
    min_score = st.slider("Minimum similarity score", 0.0, 1.0, rag.MIN_SCORE, 0.05)
    st.caption(f"LLM: `{rag.LLM_MODEL}`  \nEmbeddings: `{rag.EMBEDDING_MODEL}`  \n"
               f"Chunks in database: **{collection.count()}**")

    if page == "💬 Chat" and st.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages = []


# ---------------------------------------------------------------
# Show the sources of one answer
# ---------------------------------------------------------------
def show_sources(chunks, cited):
    if not chunks:
        st.caption("No document matched this question well enough, so no sources were used.")
        return

    # 1. The cited documents (short list, like footnotes)
    cited_docs = []
    for n in sorted(cited):
        c = chunks[n - 1]
        label = f"📄 **[{n}]** {c['source']}, page {c['page']}"
        if label not in cited_docs:
            cited_docs.append(label)
    if cited_docs:
        st.markdown("**Sources:**  \n" + "  \n".join(cited_docs))
    else:
        st.caption("⚠️ The answer did not cite any source.")

    # 2. Every retrieved chunk, with its score and whether the LLM used it
    with st.expander(f"🔍 Retrieved chunks: {len(chunks)} retrieved, {len(cited)} cited in the answer"):
        for i, c in enumerate(chunks, start=1):
            used = i in cited
            badge = "✅ Cited in answer" if used else "⚪ Retrieved, not cited"
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**[Source {i}] {c['source']}**, page {c['page']}  \n"
                              f"<small>{c['category']} · `{c['chunk_id']}`</small>",
                              unsafe_allow_html=True)
                right.metric("Similarity", f"{c['score']:.3f}", label_visibility="visible")
                right.caption(badge)
                st.code(c["text"], language=None, wrap_lines=True)


# ---------------------------------------------------------------
# PAGE 1: CHAT
# ---------------------------------------------------------------
def chat_page():
    st.title("💬 Ask about TechNova policies")
    st.caption("Answers come only from the company policy documents, with the source for every fact.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Replay the conversation so far
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(safe_md(msg["content"]))
            if msg["role"] == "assistant":
                show_sources(msg["chunks"], msg["cited"])

    # Example questions when the chat is empty
    example = None
    examples_box = st.empty()
    if not st.session_state.messages:
        with examples_box.container():
            st.markdown("**Try one of these:**")
            examples = ["How many weeks of maternity leave do I get?",
                        "What percentage of my basic salary goes to PF?",
                        "Can I withdraw my resignation after submitting it?"]
            for col, q in zip(st.columns(len(examples)), examples):
                if col.button(q, width="stretch"):
                    example = q

    question = st.chat_input("Ask a question about leave, payroll, benefits, IT...") or example
    if not question:
        return
    examples_box.empty()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(safe_md(question))

    with st.chat_message("assistant"):
        with st.spinner("Searching the policies..."):
            try:
                result = rag.ask(question, embedder, collection, llm, top_k, min_score)
            except Exception as e:
                st.error(f"The LLM call failed: {e}")
                st.session_state.messages.pop()
                return
        st.markdown(safe_md(result["answer"]))
        show_sources(result["chunks"], result["cited"])

    st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                      "chunks": result["chunks"], "cited": result["cited"]})


# ---------------------------------------------------------------
# PAGE 2: EVALUATION
# ---------------------------------------------------------------
METRIC_HELP = {
    "Hit rate @K": "Answerable questions where a top-K chunk from the right file contains the expected fact.",
    "MRR": "Mean Reciprocal Rank: 1.0 = right chunk always first, 0.5 = usually second.",
    "Context precision": "Share of retrieved chunks that come from the expected file(s).",
    "Correct (text check)": "Answer contains the expected text exactly. Strict but free.",
    "Correct (LLM judge)": "LLM judge says the answer gives the right fact (different wording allowed).",
    "Faithfulness": "LLM judge: every claim is supported by the retrieved chunks (no hallucination).",
    "Answer relevance": "LLM judge: the answer actually addresses the question.",
    "Citation rate": "Answer contains at least one valid [Source N].",
    "Honest refusals": "Off-topic questions where the bot correctly said it doesn't know.",
}


def show_scores(data):
    s = data["summary"]
    st.caption(f"Last run: **{data['run_at']}** · top-K {data['settings']['top_k']} · "
               f"min score {data['settings']['min_score']} · {len(data['rows'])} questions")

    def card(col, name):
        value = s[name]
        if value is None:                       # no questions of this kind in the run
            text = "–"
        else:
            text = f"{value:.3f}" if name == "MRR" else f"{value:.0f}%"
        col.metric(name, text, help=METRIC_HELP[name])

    st.subheader("🔎 Retrieval")
    for col, name in zip(st.columns(3), ["Hit rate @K", "MRR", "Context precision"]):
        card(col, name)

    st.subheader("✍️ Generation")
    names = ["Correct (text check)", "Correct (LLM judge)", "Faithfulness",
             "Answer relevance", "Citation rate", "Honest refusals"]
    for col, name in zip(st.columns(len(names)), names):
        card(col, name)

    rows = pd.DataFrame(data["rows"])

    # Scores per question type: shows WHERE the system is weak (tables? Word files?)
    answerable = rows[rows["type"] != "unanswerable"]
    if not answerable.empty:
        st.subheader("📂 By question type")
        by_type = (answerable.groupby("type")[["hit", "correct", "judge_correct", "faithful"]]
                   .mean().mul(100).round(0)
                   .rename(columns={"hit": "Hit rate %", "correct": "Correct (text) %",
                                    "judge_correct": "Correct (judge) %", "faithful": "Faithful %"}))
        by_type.insert(0, "Questions", answerable.groupby("type").size())
        st.dataframe(by_type, width="stretch")

    # Every question in one table
    st.subheader("🧾 All questions")
    table = rows.copy()
    for col in ["hit", "correct", "judge_correct", "faithful", "relevant", "cited", "honest"]:
        if col in table:
            table[col] = table[col].map({True: "✅", False: "❌"}).fillna("–")
    show_cols = [c for c in ["id", "type", "question", "hit", "rank", "correct", "judge_correct",
                             "faithful", "relevant", "cited", "honest"] if c in table]
    st.dataframe(table[show_cols], width="stretch", hide_index=True)
    st.download_button("⬇️ Download results (CSV)", rows.to_csv(index=False).encode("utf-8"),
                       "eval_results.csv", "text/csv")

    # Look at one question in detail
    st.subheader("🔬 Inspect one question")
    chosen = st.selectbox("Question", rows["id"] + " · " + rows["question"])
    r = rows[rows["id"] == chosen.split(" · ")[0]].iloc[0]
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Expected fact:** `{r['expected'] or '(should say it does not know)'}`")
        st.markdown("**Bot answer:**")
        st.info(safe_md(r["answer"]))
        if isinstance(r.get("judge_reason"), str):
            st.markdown(f"**Judge says:** {safe_md(r['judge_reason'])}")
    with right:
        st.markdown("**Retrieved chunks (file, page, score):**")
        st.write(r["retrieved"] or "Nothing retrieved")


def evaluation_page():
    st.title("📊 RAG evaluation")
    st.caption("Measures the two halves of RAG on a test set with known answers: "
               "did we **find** the right chunks, and did the LLM **write** a correct, grounded answer?")

    with st.expander("ℹ️ What do the metrics mean?"):
        st.table(pd.DataFrame({"Metric": METRIC_HELP.keys(), "Meaning": METRIC_HELP.values()}))
        st.markdown("Faithfulness, relevance and judged correctness use **LLM-as-a-judge** "
                    "(Gemini grades each answer). The judge can be wrong too, so the plain text check "
                    "stays next to it. When they disagree, read the answer yourself.")

    tests = ev.load_tests()
    types = sorted({t["type"] for t in tests})

    with st.form("run_eval"):
        c1, c2 = st.columns([3, 1])
        chosen_types = c1.multiselect("Question types to test", types, default=types)
        pause = c2.number_input("Pause between LLM calls (s)", 0, 30, 5,
                                help="Free Gemini keys allow only a few calls per minute.")
        selected = [t for t in tests if t["type"] in chosen_types]
        st.caption(f"{len(selected)} questions · about {2 * len(selected)} Gemini calls · "
                   f"uses the top-K / min score from the sidebar")
        start = st.form_submit_button("▶️ Run evaluation", type="primary")

    if start and selected:
        rows = []
        bar = st.progress(0.0, text="Starting...")
        for i, t in enumerate(selected, start=1):
            bar.progress((i - 1) / len(selected), text=f"{i}/{len(selected)}: {t['question']} "
                     "(if the rate limit is hit, it waits a minute and continues)")
            try:
                rows.append(ev.evaluate_one(t, embedder, collection, llm,
                                            top_k, min_score, rag.LLM_MODEL, pause))
            except Exception as e:
                st.error(f"Stopped at {t['id']}: {e}")
                break
        bar.empty()
        if rows:
            ev.save_results(rows, {"top_k": top_k, "min_score": min_score, "model": rag.LLM_MODEL})
            st.success(f"Evaluated {len(rows)} questions. Results saved to eval_results.json.")

    data = ev.load_results()
    if data:
        show_scores(data)
    else:
        st.info("No results yet. Click **Run evaluation** to create your first baseline.")


if page == "💬 Chat":
    chat_page()
else:
    evaluation_page()

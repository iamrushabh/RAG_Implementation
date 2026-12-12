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
    "Hit rate @K": "Questions where the retrieved chunks contain ALL the evidence sentences from the answer key.",
    "MRR": "Mean Reciprocal Rank: 1.0 = the evidence is always in the first chunk, 0.5 = usually second.",
    "Context precision": "Share of retrieved chunks that come from the right PDF(s).",
    "Citation rate": "The answer contains at least one valid [Source N].",
}

YES_NO_COLUMNS = ["hit", "cited"]


def show_scores(data):
    s = data["summary"]
    st.caption(f"Last run: **{data['run_at']}** · top-K {data['settings']['top_k']} · "
               f"min score {data['settings']['min_score']} · {len(data['rows'])} questions")

    def card(col, name):
        value = s.get(name)
        if value is None:
            text = "–"
        elif name == "MRR":
            text = f"{value:.3f}"
        else:
            text = f"{value:.0f}%"
        col.metric(name, text, help=METRIC_HELP[name])

    st.subheader("🔎 Search")
    for col, name in zip(st.columns(3), ["Hit rate @K", "MRR", "Context precision"]):
        card(col, name)

    st.subheader("✍️ Answer")
    card(st.columns(3)[0], "Citation rate")
    st.caption("Is the answer correct? Check it yourself: compare the bot's answer with the expected answer below.")

    rows = pd.DataFrame(data["rows"])
    if "category" not in rows:                  # results from the old test set: run again
        st.warning("These results are from the old test set. Click **Run evaluation** to make new ones.")
        return

    # Scores per group: shows WHERE the chatbot is weak
    group_by = st.radio("Group scores by", ["category", "difficulty"], horizontal=True)
    by_group = rows.groupby(group_by)[["hit", "cited"]].mean().mul(100).round(0)
    by_group.columns = ["Hit rate %", "Cited %"]
    by_group.insert(0, "Questions", rows.groupby(group_by).size())
    st.dataframe(by_group, width="stretch")

    # Every question in one table
    st.subheader("🧾 All questions")
    table = rows.copy()
    for col in YES_NO_COLUMNS:
        table[col] = table[col].map({True: "✅", False: "❌"})
    show_cols = ["id", "category", "question", "expected", "answer", "hit", "rank", "cited"]
    st.dataframe(table[show_cols], width="stretch", hide_index=True)
    st.download_button("⬇️ Download results (CSV)", rows.to_csv(index=False).encode("utf-8"),
                       "eval_results.csv", "text/csv")

    # Look at one question in detail
    st.subheader("🔬 Inspect one question")
    chosen = st.selectbox("Question", rows["id"] + " · " + rows["question"])
    r = rows[rows["id"] == chosen.split(" · ")[0]].iloc[0]
    left, right = st.columns(2)
    with left:
        st.markdown("**Expected answer:**")
        st.success(safe_md(r["expected"]))
        st.markdown("**Bot answer:**")
        st.info(safe_md(r["answer"]))
    with right:
        st.markdown("**Retrieved chunks (file, page, score):**")
        st.write(r["retrieved"] or "Nothing retrieved")


def evaluation_page():
    st.title("📊 RAG evaluation")
    st.caption("The chatbot gets only the question. The answer key is used afterwards: the evidence marks "
               "the **search** automatically, and you compare the bot's answer with the expected answer.")

    with st.expander("ℹ️ What do the scores mean?"):
        st.table(pd.DataFrame({"Score": METRIC_HELP.keys(), "Meaning": METRIC_HELP.values()}))

    tests = ev.load_tests()
    categories = sorted({t["category"] for t in tests})

    with st.form("run_eval"):
        c1, c2 = st.columns([3, 1])
        chosen = c1.multiselect("Categories to test", categories, default=categories)
        pause = c2.number_input("Pause between LLM calls (s)", 0, 30, 5,
                                help="Free Gemini keys allow only a few calls per minute.")
        selected = [t for t in tests if t["category"] in chosen]
        st.caption(f"{len(selected)} questions · at most {len(selected)} Gemini calls (one answer each) · "
                   f"uses the top-K / min score from the sidebar")
        start = st.form_submit_button("▶️ Run evaluation", type="primary")

    if start and selected:
        rows = []
        bar = st.progress(0.0, text="Starting...")
        for i, t in enumerate(selected, start=1):
            bar.progress((i - 1) / len(selected), text=f"{i}/{len(selected)}: {t['question']} "
                         "(if Gemini is busy, it waits a minute and continues)")
            try:
                rows.append(ev.evaluate_one(t, embedder, collection, llm,
                                            top_k, min_score, rag.LLM_MODEL, pause))
            except Exception as e:
                st.error(f"Stopped at {t['id']}: {e}")
                break
        bar.empty()
        if rows:                                 # save what we have, even if it stopped early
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

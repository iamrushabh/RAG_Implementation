"""
TECHNOVA HR ASSISTANT: the business version of the app (for demos and for Azure)

Pages:  💬 Ask HR  ·  📊 Quality report  ·  ⚙️ How it works
The chatbot itself is the same v3 chatbot (rag_engine.py in Step 8 -> Step 7 files).

Run it on your laptop:
    cd rag_chatbot\\Step_9_Deploy_Azure
    ..\\..\\ragenv\\Scripts\\streamlit.exe run business_app.py
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

THIS_FOLDER = Path(__file__).parent                                  # Step_9_Deploy_Azure
STEP8_FOLDER = THIS_FOLDER.parent / "Step_8_Streamlit_App"
sys.path.append(str(STEP8_FOLDER))                                   # to import rag_engine

RESULTS_FILE = STEP8_FOLDER / "eval_results_v3_eval_set.json"        # the last evaluation run
FEEDBACK_FILE = THIS_FOLDER / "feedback.jsonl"                       # 👍 / 👎 from users

st.set_page_config(page_title="TechNova HR Assistant", page_icon="💼", layout="wide")

EXAMPLES = {
    "🌴 Leave": ["How many casual leave days do I get in a year?",
                "I want to visit Elephanta Caves for 5 days. Which leave should I apply for?"],
    "💰 Salary": ["How much salary advance can I take, and how do I repay it?",
                 "What is the HRA if my fixed CTC is Rs 9,60,000 a year?"],
    "📅 Holidays": ["Is Makar Sankranti a holiday in Pune?",
                   "How many holidays does the Bengaluru office get in 2026?"],
    "🚪 Exit": ["What is the notice period for grade G3?",
               "When do I get my relieving and experience letters?"],
}

# A little styling: a coloured banner, cards and source "chips"
st.markdown("""
<style>
.hero {background: linear-gradient(90deg, #0B3D91 0%, #1565C0 60%, #00897B 100%);
       color: white; padding: 1.6rem 2rem; border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; font-size: 2rem;}
.hero p  {color: #E3F2FD; margin: .4rem 0 0 0; font-size: 1.05rem;}
.chip {display: inline-block; background: #EEF3FB; color: #0B3D91; border: 1px solid #C9D8F0;
       border-radius: 999px; padding: 2px 12px; margin: 2px 4px 2px 0; font-size: .85rem;}
.step {background: #F4F6FA; border-radius: 12px; padding: 1rem; height: 100%;}
.step h4 {margin-top: 0;}
</style>
""", unsafe_allow_html=True)


# ===============================================================
# LOAD THE CHATBOT (once: about 30 seconds the first time)
# ===============================================================
with st.spinner("Starting the assistant (about 30 seconds the first time)..."):
    try:
        import rag_engine as rag                  # noqa: E402
    except Exception as e:
        st.error(f"The assistant could not start: {e}")
        st.stop()


@st.cache_data
def document_count():
    return len({chunk["source"] for chunk in rag.retriever.CHUNKS.values()})


@st.cache_data
def load_quality_report():
    if not RESULTS_FILE.exists():
        return None
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


def safe_md(text):
    return text.replace("$", "\\$")               # Streamlit reads "$...$" as a maths formula


def nice_source(chunk):
    # "Leave_Policy.pdf" + "4.1 Casual Leave (CL)" + 11  ->  "Leave Policy · 4.1 Casual Leave (CL) · page 11"
    name = chunk["source"].rsplit(".", 1)[0].replace("_", " ")
    label = f"{name} · {chunk['section']}"
    if chunk.get("page", 0) > 0:
        label += f" · page {chunk['page']}"
    return label


def friendly_error(error):
    text = str(error).lower()
    if "per day" in text:
        return "The assistant has reached today's usage limit. Please try again later."
    if "429" in text or "503" in text:
        return "The assistant is very busy right now. Please try again in a minute."
    return f"Something went wrong: {error}"


def save_feedback(message, score):
    record = {"time": datetime.now().isoformat(timespec="seconds"), "question": message["question"],
              "answer": message["content"], "thumbs_up": score == 1}
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ===============================================================
# SIDEBAR
# ===============================================================
def show_sidebar():
    with st.sidebar:
        st.markdown("## 💼 TechNova HR")
        page = st.radio("Menu", ["💬 Ask HR", "📊 Quality report", "⚙️ How it works"],
                        label_visibility="collapsed")
        st.divider()
        if page == "💬 Ask HR":
            if st.button("➕ New chat", width="stretch"):
                st.session_state.messages = []
                st.session_state.feedback_saved = set()
                st.rerun()
            st.toggle("🔧 Behind the scenes", key="tech_view",
                      help="Show the searches and the scores for each answer (for technical viewers).")
        st.divider()
        st.caption("Demo with dummy TechNova data.  \nAnswers come only from the company policy documents.")
    return page


# ===============================================================
# PAGE 1: ASK HR
# ===============================================================
def show_welcome():
    st.markdown("""<div class="hero"><h1>💼 TechNova HR Assistant</h1>
    <p>Ask any question about TechNova HR policies. Every answer comes from the official documents,
    with the source for each fact.</p></div>""", unsafe_allow_html=True)

    report = load_quality_report()
    correct = report["summary"].get("Correct answers") if report else None
    tiles = st.columns(4)
    tiles[0].metric("Policy documents", document_count())
    tiles[1].metric("Searchable passages", f"{rag.chunk_count():,}")
    tiles[2].metric("Correct in testing", f"{correct:.0f}%" if correct is not None else "–")
    tiles[3].metric("Typical answer time", "5–10 s")

    st.markdown("#### Try a question")
    for column, (topic, questions) in zip(st.columns(4), EXAMPLES.items()):
        with column:
            st.markdown(f"**{topic}**")
            for question in questions:
                if st.button(question, key=question, width="stretch"):
                    st.session_state.pending = question
                    st.rerun()


def show_sources(message):
    chunks = message["chunks"]
    used = [chunks[n - 1] for n in sorted(message["cited"])] or chunks[:3]   # cited ones, else the top 3
    st.markdown(" ".join(f'<span class="chip">📄 {nice_source(c)}</span>' for c in used),
                unsafe_allow_html=True)
    with st.expander("Read the policy text"):
        for chunk in used:
            st.markdown(f"**{nice_source(chunk)}**")
            st.text(chunk["text"])


def show_behind_the_scenes(message):
    with st.expander("🔧 Behind the scenes"):
        st.caption(f"Answered in {message['seconds']:.1f} s · {len(message['chunks'])} passages sent to the AI")
        st.markdown("**Searches planned by the AI:**")
        for search in message["searches"]:
            st.markdown(f"- {search}")
        st.markdown("**Passages found (re-ranker score: higher = better match):**")
        for i, chunk in enumerate(message["chunks"], start=1):
            star = " ✅ used in the answer" if i in message["cited"] else ""
            st.markdown(f"{i}. {nice_source(chunk)} — score {chunk['score']}{star}")


def show_answer(message, index):
    st.markdown(safe_md(message["content"]))
    if message["chunks"] and message["content"] != rag.NO_ANSWER:
        show_sources(message)
    if st.session_state.get("tech_view"):
        show_behind_the_scenes(message)

    score = st.feedback("thumbs", key=f"feedback_{index}")
    if score is not None and index not in st.session_state.feedback_saved:
        save_feedback(message, score)
        st.session_state.feedback_saved.add(index)
        st.toast("Thank you for your feedback!")


def get_history():
    # [(question, answer), ...] from the chat so far (for follow-up questions)
    msgs = st.session_state.messages
    return [(q["content"], a["content"]) for q, a in zip(msgs[::2], msgs[1::2])]


def ask_hr_page():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("feedback_saved", set())

    if not st.session_state.messages:
        show_welcome()
    else:
        st.markdown("### 💼 TechNova HR Assistant")

    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "💼"):
            if message["role"] == "user":
                st.markdown(safe_md(message["content"]))
            else:
                show_answer(message, index)

    typed = st.chat_input("Ask about leave, salary, holidays, exit...")
    question = typed or st.session_state.pop("pending", None)
    if not question:
        return

    history = get_history()
    with st.chat_message("user", avatar="🧑"):
        st.markdown(safe_md(question))
    with st.chat_message("assistant", avatar="💼"):
        with st.spinner("Reading the policies..."):
            start = time.time()
            try:
                result = rag.ask(question, history)
            except Exception as e:
                st.error(friendly_error(e))
                return
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({
        "role": "assistant", "content": result["answer"], "question": question,
        "chunks": result["chunks"], "cited": result["cited"], "searches": result["searches"],
        "seconds": time.time() - start,
    })
    st.rerun()                                    # show it with the sources and the 👍 / 👎


# ===============================================================
# PAGE 2: QUALITY REPORT
# ===============================================================
def quality_page():
    st.markdown("## 📊 Quality report")
    report = load_quality_report()
    if not report:
        st.info("No test results yet. Run the evaluation in the Step 8 app first.")
        return
    scores, rows = report["summary"], pd.DataFrame(report["rows"])
    st.caption(f"Tested on **{len(rows)} questions** written from the policy documents · "
               f"last run {report['run_at']} · answers checked automatically by an AI judge")

    def tile(column, label, name, help_text):
        value = scores.get(name)
        column.metric(label, f"{value:.0f}%" if value is not None else "–", help=help_text)

    st.markdown("#### Answers")
    c = st.columns(4)
    tile(c[0], "✅ Correct answers", "Correct answers", "All important facts agree with the expected answer.")
    tile(c[1], "⚠️ Wrong answers", "Wrong answers", "A fact disagrees with the expected answer. Lower is better.")
    tile(c[2], "📄 Answers with a source", "Citation rate", "The answer shows which document it comes from.")
    if "Correct refusals" in scores:              # only if the test had "should refuse" questions
        tile(c[3], "🛑 Correct refusals", "Correct refusals",
             "Questions the documents don't cover, where the assistant correctly said it doesn't know.")

    st.markdown("#### Results by policy area")
    if "verdict" in rows:
        rows["Correct %"] = (rows["verdict"] == "correct") * 100
        rows["Partly correct %"] = (rows["verdict"] == "partly") * 100
        table = rows.groupby("topic")[["Correct %", "Partly correct %"]].mean().round(0)
        table.insert(0, "Questions", rows.groupby("topic").size())
        st.dataframe(table, width="stretch")

    with st.expander("Technical search scores"):
        c = st.columns(4)
        tile(c[0], "Hit rate", "Hit rate @K", "The passages contained all the facts needed.")
        tile(c[1], "Context recall", "Context recall", "Share of the needed facts that were found.")
        c[2].metric("MRR", f"{scores.get('MRR', 0):.3f}", help="1.0 = the best passage is always first.")
        tile(c[3], "Context precision", "Context precision", "Share of passages from the right document.")


# ===============================================================
# PAGE 3: HOW IT WORKS
# ===============================================================
def how_it_works_page():
    st.markdown("## ⚙️ How it works")
    st.markdown("The assistant uses **RAG** (Retrieval-Augmented Generation): it first **finds** the right "
                "policy text, then an AI **writes** the answer from that text only.")
    steps = [
        ("1. Understand", "The AI turns your question into 1 to 3 precise searches, using HR policy words."),
        ("2. Search", f"It searches {rag.chunk_count():,} passages from {document_count()} documents "
                      "by meaning **and** by exact words."),
        ("3. Pick the best", "A second AI model reads the candidates and keeps only the best matches."),
        ("4. Answer", "The AI answers from those passages only, with the source for every fact. "
                      "If the answer is not in the documents, it says so."),
    ]
    for column, (title, text) in zip(st.columns(4), steps):
        column.markdown(f'<div class="step"><h4>{title}</h4>{text}</div>', unsafe_allow_html=True)

    st.markdown("#### Technology")
    st.table(pd.DataFrame([
        ["Documents", "PDF, Word and Excel HR policies (current 2026 and archived 2025 versions)"],
        ["Search", f"ChromaDB vectors ({rag.EMBEDDING_MODEL}) + BM25 word search + re-ranker"],
        ["AI model", rag.LLM_MODEL],
        ["App", "Streamlit, in a Docker container in the cloud (Google Cloud Run)"],
    ], columns=["Part", "What we use"]).set_index("Part"))


# ===============================================================
# START
# ===============================================================
page = show_sidebar()
if page == "💬 Ask HR":
    ask_hr_page()
elif page == "📊 Quality report":
    quality_page()
else:
    how_it_works_page()

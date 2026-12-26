"""
THE APP = see and compare the 3 RAG methods.

4 pages:
  1. Documents  : the files, and what the RAG reads from them
  2. Chunks     : how each method cuts the documents into pieces
  3. Ask        : ask a question, see the retrieved chunks and the answer of each method
  4. Evaluation : the metrics of the 3 methods, side by side

Run it (from this folder):
    streamlit run app.py
"""
import json
import time
from collections import Counter

import altair as alt
import openpyxl
import pandas as pd
import pymupdf
import streamlit as st

import answer
import ingestion

st.set_page_config(page_title="TechNova RAG Lab", page_icon="📚", layout="wide")

# One fixed colour per method (the same on every chart)
METHOD_NAMES = ["Naive RAG", "Hybrid RAG", "Re-rank RAG"]
METHOD_COLORS = ["#257de0", "#f47230", "#00b894"]
METHOD_INFO = {
    "Naive RAG": "200-word chunks · meaning search",
    "Hybrid RAG": "whole-line chunks · meaning + keyword search (RRF)",
    "Re-rank RAG": "hybrid search · then a CrossEncoder re-orders the top 20",
}
METRICS = ["Hit Rate", "MRR", "Precision", "Recall", "Context Precision"]
FILE_TYPES = {".pdf": "PDF", ".docx": "Word", ".xlsx": "Excel"}


# ---------------------------------------------------------------
# Loading (cached: done once, then reused)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="First start: reading the documents and building the databases (about 5 minutes)...")
def load_methods():
    """The 3 RAG methods: {name: module}. Each module has search(question, top_k)."""
    import hybrid_rag
    import naive_rag
    import rerank_rag
    return {module.NAME: module for module in (naive_rag, hybrid_rag, rerank_rag)}


@st.cache_data(show_spinner=False)
def load_documents():
    return ingestion.load_documents()


@st.cache_data(show_spinner=False)
def file_list():
    """One row per document file in the dataset folder."""
    return [path for path in sorted(ingestion.DATA_FOLDER.rglob("*")) if path.suffix in FILE_TYPES]


def category(path):
    """'1_HR_Policies' -> 'HR Policies'"""
    return path.parent.name.split("_", 1)[-1].replace("_", " ")


@st.cache_data(show_spinner=False)
def pdf_page_image(path_text, page_number):
    """One PDF page as a PNG picture."""
    with pymupdf.open(path_text) as pdf:
        return pdf[page_number - 1].get_pixmap(dpi=110).tobytes("png")


def sheet_table(path, sheet_name):
    """One Excel sheet as a table, with the cells written the same way the RAG reads them."""
    workbook = openpyxl.load_workbook(path, data_only=True)
    rows = [[ingestion.cell_to_text(cell) for cell in row] for row in workbook[sheet_name].iter_rows()]
    rows = [row for row in rows if any(row)]
    header = [name or f"Column {number}" for number, name in enumerate(rows[0], start=1)]
    return pd.DataFrame(rows[1:], columns=header)


# ---------------------------------------------------------------
# Page 1: Documents
# ---------------------------------------------------------------
def documents_page():
    st.header("Documents")
    st.caption("The company files the chatbot learns from. Every method reads the same text.")

    documents = load_documents()
    methods = load_methods()
    records_per_file = Counter(doc["source"] for doc in documents)
    naive_chunks = Counter(chunk["source"] for chunk in methods["Naive RAG"].CHUNKS.values())
    line_chunks = Counter(chunk["source"] for chunk in methods["Hybrid RAG"].CHUNKS.values())

    files = file_list()
    tiles = st.columns(4)
    tiles[0].metric("Files", len(files))
    tiles[1].metric("Pages / sheets read", len(documents))
    tiles[2].metric("Naive chunks", sum(naive_chunks.values()))
    tiles[3].metric("Hybrid & Re-rank chunks", sum(line_chunks.values()))

    table = pd.DataFrame([{
        "Category": category(path),
        "File": path.name,
        "Type": FILE_TYPES[path.suffix],
        "Pages / sheets": records_per_file[path.name],
        "Size (KB)": round(path.stat().st_size / 1024),
        "Naive chunks": naive_chunks[path.name],
        "Hybrid chunks": line_chunks[path.name],
    } for path in files])
    st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("View a document")
    path = st.selectbox("Document", files, format_func=lambda p: f"{p.name}  ·  {category(p)}")
    pages = [doc for doc in documents if doc["source"] == path.name]

    if path.suffix == ".pdf":
        number = st.number_input("Page", min_value=1, max_value=max(len(pages), 1), value=1)
        original, extracted = st.tabs(["Original page", "Text the RAG reads"])
        with original:
            st.image(pdf_page_image(str(path), number))
        with extracted:
            page_text = next((doc["text"] for doc in pages if doc["page"] == number), "(empty page)")
            st.code(page_text, language=None, wrap_lines=True, height=500)

    elif path.suffix == ".docx":
        st.code(pages[0]["text"] if pages else "", language=None, wrap_lines=True, height=500)

    else:   # Excel: only the policy sheets are shown, the same ones the RAG reads
        sheets = ingestion.POLICY_SHEETS.get(path.name, [])
        st.info("Only the policy sheets are shown and used. Sheets with employee names are "
                "skipped on purpose: personal data never goes into the chatbot.", icon="🔒")
        for tab, sheet_name in zip(st.tabs(sheets), sheets):
            with tab:
                st.dataframe(sheet_table(path, sheet_name), hide_index=True, width="stretch")

    if path.suffix != ".xlsx":
        st.download_button("Download the original file", path.read_bytes(), file_name=path.name)


# ---------------------------------------------------------------
# Page 2: Chunks
# ---------------------------------------------------------------
def chunks_page():
    st.header("Chunks")
    st.caption("How each method cuts the documents into small pieces before searching.")

    methods = load_methods()
    choice = st.segmented_control(
        "Chunking method",
        ["Naive RAG", "Hybrid & Re-rank RAG"],
        default="Naive RAG",
        help="Hybrid and Re-rank use the same chunks. They differ only in how they search.",
    ) or "Naive RAG"
    module = methods["Naive RAG"] if choice == "Naive RAG" else methods["Hybrid RAG"]
    if choice == "Naive RAG":
        st.markdown(f"**Fixed size:** every page is cut every **{module.CHUNK_SIZE} words**, and neighbouring "
                    f"chunks share **{module.OVERLAP} words**. A cut can fall in the middle of a table row.")
    else:
        st.markdown(f"**Whole lines:** lines are packed together up to **{module.MAX_WORDS} words**, so a table "
                    "row is never cut. Each chunk starts with the document name.")

    chunks = list(module.CHUNKS.values())
    left, right = st.columns([1, 1])
    source = left.selectbox("Document", ["All documents"] + sorted({c["source"] for c in chunks}))
    words = right.text_input("Contains text", placeholder="for example: casual leave")
    if source != "All documents":
        chunks = [c for c in chunks if c["source"] == source]
    if words:
        chunks = [c for c in chunks if words.lower() in c["text"].lower()]
    chunks.sort(key=lambda c: (c["source"], c["page"], c["id"]))

    sizes = [len(c["text"].split()) for c in chunks] or [0]
    tiles = st.columns(4)
    tiles[0].metric("Chunks", len(chunks))
    tiles[1].metric("Average words", round(sum(sizes) / len(sizes)))
    tiles[2].metric("Smallest", min(sizes))
    tiles[3].metric("Largest", max(sizes))

    per_page = 10
    pages = max((len(chunks) - 1) // per_page + 1, 1)
    page = st.number_input(f"Page (of {pages})", min_value=1, max_value=pages, value=1)
    for chunk in chunks[(page - 1) * per_page: page * per_page]:
        with st.container(border=True):
            st.markdown(f"**{chunk['source']}** · page {chunk['page']} · {len(chunk['text'].split())} words  \n"
                        f"`{chunk['id']}`")
            st.code(chunk["text"], language=None, wrap_lines=True)


# ---------------------------------------------------------------
# Page 3: Ask
# ---------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_search(method_name, question, top_k):
    """Search with one method. Gives (chunks, seconds)."""
    start = time.time()
    chunks = load_methods()[method_name].search(question, top_k=top_k)
    return chunks, time.time() - start


@st.cache_data(show_spinner=False)
def run_answer(question, chunks):
    """The LLM answer (cached, so the same question is not paid for twice)."""
    return answer.answer(question, list(chunks))


def show_result(method_name, question, top_k, with_answer):
    """One method: its answer, then the chunks it retrieved."""
    module = load_methods()[method_name]
    color = METHOD_COLORS[METHOD_NAMES.index(method_name)]
    chunks, seconds = run_search(method_name, question, top_k)

    st.markdown(f"<h4 style='border-left:4px solid {color};padding-left:8px;margin-bottom:0'>{method_name}</h4>",
                unsafe_allow_html=True)
    st.caption(f"{METHOD_INFO[method_name]} · search took {seconds:.2f} s")

    if with_answer:
        with st.container(border=True):
            st.markdown("**Answer**")
            try:
                with st.spinner("Writing the answer..."):
                    text = run_answer(question, tuple(chunks))
                st.markdown(text.replace("$", r"\$"))
            except Exception as error:                    # for example: no internet, or a wrong key
                st.error(f"Could not get an answer: {error}")

    st.markdown(f"**Retrieved chunks** (score = {module.SCORE_NAME})")
    for number, chunk in enumerate(chunks, start=1):
        label = f"Source {number} · {chunk['source']} · page {chunk['page']} · {module.SCORE_NAME} {chunk['score']}"
        with st.expander(label, expanded=(number == 1)):
            st.code(chunk["text"], language=None, wrap_lines=True)


def ask_page():
    st.header("Ask a question")
    st.caption("Each method retrieves its chunks, and the same LLM prompt writes the answer from them.")

    examples = [
        "How many casual leaves do I get in a year?",
        "What is the income tax rate for income between 16 and 20 lakh?",
        "Is Good Friday a holiday in Pune in 2026?",
        "How is gratuity calculated?",
    ]
    picked = st.pills("Examples", examples)
    with st.form("question_form"):
        question = st.text_input("Your question", value=picked or "", placeholder="Type a question about TechNova policies")
        settings = st.columns([2, 1, 1])
        chosen = settings[0].multiselect("Methods", METHOD_NAMES, default=METHOD_NAMES)
        top_k = settings[1].slider("Chunks per method (K)", 1, 6, 3)
        with_answer = settings[2].toggle("Write answers with the LLM", value=answer.has_llm(), disabled=not answer.has_llm(),
                                         help=None if answer.has_llm() else "Add GEMINI_API_KEY to the .env file to get answers.")
        submitted = st.form_submit_button("Search", type="primary")

    if not (submitted or picked) or not question.strip():
        st.info("Pick an example or type a question, then press **Search**.")
        return
    if not chosen:
        st.warning("Choose at least one method.")
        return

    for column, method_name in zip(st.columns(len(chosen)), chosen):
        with column:
            show_result(method_name, question.strip(), top_k, with_answer)


# ---------------------------------------------------------------
# Page 4: Evaluation
# ---------------------------------------------------------------
def load_results():
    import evaluate
    if evaluate.RESULTS_FILE.exists():
        return json.loads(evaluate.RESULTS_FILE.read_text(encoding="utf-8"))
    return None


def method_scale():
    return alt.Scale(domain=METHOD_NAMES, range=METHOD_COLORS)


def evaluation_page():
    st.header("Evaluation")
    results = load_results()
    if results is None:
        st.info("No results yet. Run the evaluation (about 5 minutes) or run `python evaluate.py`.")
        if st.button("Run the evaluation", type="primary"):
            import evaluate
            load_methods()
            with st.spinner("Testing all 3 methods on every question..."):
                evaluate.evaluate()
            st.rerun()
        return

    st.caption(f"{results['questions']} test questions with an answer in the documents "
               f"(from {results['test_file']}). A chunk counts as relevant if it contains the evidence sentence. "
               "No LLM is used, so the scores measure the search only.")
    top_k = st.segmented_control("Chunks looked at (K)", [3, 6], default=3, format_func=lambda k: f"Top {k}") or 3

    summary = pd.DataFrame([row for row in results["summary"] if row["K"] == top_k]).set_index("Method")
    summary = summary.loc[METHOD_NAMES]

    # Headline: Hit Rate of each method, compared with naive
    tiles = st.columns(3)
    for tile, method_name in zip(tiles, METHOD_NAMES):
        value = summary.loc[method_name, "Hit Rate"]
        change = value - summary.loc["Naive RAG", "Hit Rate"]
        tile.metric(f"{method_name} · Hit Rate@{top_k}", f"{value:.1%}",
                    delta=None if method_name == "Naive RAG" else f"{change:+.1%} vs naive")

    # Table (best value of each metric in bold)
    st.subheader(f"Metrics @ K = {top_k}")
    table = summary[METRICS + ["Seconds per question"]]
    styled = (table.style.format("{:.3f}")
              .highlight_max(subset=METRICS, props="font-weight:700;background-color:#e6f4ea")
              .highlight_min(subset=["Seconds per question"], props="font-weight:700;background-color:#e6f4ea"))
    st.dataframe(styled, width="stretch")

    # Chart: the 5 metrics, one bar per method
    long = table[METRICS].reset_index().melt(id_vars="Method", var_name="Metric", value_name="Score")
    chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke="#ffffff", strokeWidth=2).encode(
        x=alt.X("Metric:N", sort=METRICS, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Method:N", sort=METHOD_NAMES),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score (0 to 1, higher is better)"),
        color=alt.Color("Method:N", scale=method_scale(), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Method", "Metric", alt.Tooltip("Score:Q", format=".3f")],
    ).properties(height=380)
    st.altair_chart(chart, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Speed")
        speed = table[["Seconds per question"]].reset_index()
        speed_chart = alt.Chart(speed).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            y=alt.Y("Method:N", sort=METHOD_NAMES, title=None),
            x=alt.X("Seconds per question:Q", title="Search time per question (seconds, lower is better)"),
            color=alt.Color("Method:N", scale=method_scale(), legend=None),
            tooltip=["Method", alt.Tooltip("Seconds per question:Q", format=".2f")],
        ).properties(height=180)
        st.altair_chart(speed_chart, width="stretch")
        st.caption("Re-ranking is slower because the CrossEncoder reads 20 (question, chunk) pairs per question.")

    # Hit rate per question category
    per_question = pd.DataFrame(results["per_question"])
    with right:
        st.subheader(f"Hit Rate@{top_k} by question type")
        by_type = pd.DataFrame({
            name: per_question[name].apply(lambda place: place is not None and place == place and place <= top_k)
            for name in METHOD_NAMES
        })
        by_type["Question type"] = per_question["category"]
        by_type = by_type.groupby("Question type")[METHOD_NAMES].mean()
        by_type.insert(0, "Questions", per_question["category"].value_counts())
        st.dataframe(by_type.style.format("{:.0%}", subset=METHOD_NAMES), width="stretch")

    st.subheader("Question by question")
    st.caption("The number is the place of the first relevant chunk in the top 6. Empty = not found.")
    only_differences = st.toggle("Only show questions where the methods disagree")
    shown = per_question.rename(columns={"id": "ID", "question": "Question", "category": "Type"})
    if only_differences:
        found = shown[METHOD_NAMES].apply(lambda row: row.notna() & (row <= top_k), axis=1)
        shown = shown[found.nunique(axis=1) > 1]
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(name, format="%d") for name in METHOD_NAMES})

    with st.expander("What do the metrics mean?"):
        st.markdown(f"""
| Metric | Formula | In plain words |
|---|---|---|
| **Hit Rate@K** | 1 if at least one relevant chunk is in the top K | Did we find the answer at all? |
| **MRR** | average of 1 ÷ place of the first relevant chunk | Is the first right chunk near the top? |
| **Precision@K** | relevant chunks ÷ K | How much of what we return is useful? |
| **Recall@K** | evidence facts found ÷ all evidence facts | Did we find **all** the facts needed? |
| **Context Precision@K** | Ragas: Σ (Precision@k × v_k) ÷ relevant chunks | Are the right chunks ranked first? |

Precision looks low for every method because many questions have only 1 or 2 relevant chunks:
with K = {top_k}, the other places must be filled with something.
""")


# ---------------------------------------------------------------
# Layout: sidebar + navigation
# ---------------------------------------------------------------
with st.sidebar:
    st.title("📚 TechNova RAG Lab")
    st.caption("Compare 3 ways of building a RAG chatbot on the same HR documents.")
    for name, color in zip(METHOD_NAMES, METHOD_COLORS):
        st.markdown(f"<div style='border-left:4px solid {color};padding-left:8px;margin:6px 0'>"
                    f"<b>{name}</b><br><span style='color:#666;font-size:0.85em'>{METHOD_INFO[name]}</span></div>",
                    unsafe_allow_html=True)
    st.divider()
    if answer.has_llm():
        st.success(f"LLM ready: {answer.LLM_MODEL}", icon="✅")
    else:
        st.warning("No GEMINI_API_KEY in .env: answers are off, search still works.", icon="⚠️")

page = st.navigation([
    st.Page(documents_page, title="Documents", icon="📄", url_path="documents"),
    st.Page(chunks_page, title="Chunks", icon="🧩", url_path="chunks"),
    st.Page(ask_page, title="Ask", icon="💬", url_path="ask", default=True),
    st.Page(evaluation_page, title="Evaluation", icon="📊", url_path="evaluation"),
], position="top")
page.run()

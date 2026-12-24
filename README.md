# TechNova HR Assistant: a RAG chatbot, built step by step

An AI assistant that answers employees' HR questions ("How many casual leaves do I get?", "What is my notice period?") **using only the company's own policy documents**, and shows **which document each answer came from**.

It is built from scratch in 9 small steps, and **each step has a beginner-friendly guide**. If you are new to RAG, you can follow along from Step 1.

> **Note:** TechNova Solutions is a made-up company. All the documents and numbers in this project are dummy data, made for learning.

---

## Contents

1. [What is RAG?](#1-what-is-rag)
2. [What the chatbot does](#2-what-the-chatbot-does)
3. [How it works](#3-how-it-works)
4. [Technology used](#4-technology-used)
5. [Project folders](#5-project-folders)
6. [The 9 steps (learning path)](#6-the-9-steps-learning-path)
7. [Run it on your computer](#7-run-it-on-your-computer)
8. [How good is it? (evaluation)](#8-how-good-is-it-evaluation)
9. [Deploy it to the cloud](#9-deploy-it-to-the-cloud)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Glossary](#11-glossary)

---

## 1. What is RAG?

**RAG = Retrieval-Augmented Generation.**

A normal AI chatbot answers from what it learned on the internet. It has never seen *your* company's policies, so it guesses, and it can make things up.

A RAG chatbot works like an open-book exam:

1. **Retrieve:** it first **searches** your documents for the paragraphs that match the question.
2. **Augment:** it gives those paragraphs to the AI, together with the question.
3. **Generate:** the AI writes the answer **only from those paragraphs** and names the source.

If the documents don't have the answer, the chatbot says so, instead of guessing.

---

## 2. What the chatbot does

- Answers questions about **HR, payroll, attendance, benefits, IT and resignation** policies.
- Shows the **source documents** for every answer, and lets you read the exact policy text.
- Understands **follow-up questions** ("And for interns?") by using the chat history.
- **Says "I don't know"** when the documents don't cover a question, or when the question is based on a wrong assumption.
- Includes a **quality report** page with the evaluation scores.
- Runs in a web browser (Streamlit) and can be **deployed to Google Cloud** in a Docker container.

**The documents it knows (17 files, 6 topics):**

| Topic | Documents |
|---|---|
| HR Policies | Employee Handbook, Leave Policy, Work From Home Policy |
| Payroll & Compensation | Payroll Guidelines, Salary Structure, Bonus & Increment Policy |
| Attendance & Working Hours | Attendance Policy, Holiday & Overtime Policy, Shift Management Policy |
| Employee Benefits | Health Insurance, Medical Reimbursement, PF & Gratuity Guidelines |
| IT & Technical Support | IT Handbook, Data Security Policy, Laptop & Asset Policy |
| Resignation & Exit | Resignation Policy, Notice Period Policy, Full & Final Settlement |

The files are PDF, Word (DOCX) and Excel (XLSX). They are in [`TechNova_Employee_Chatbot_Dataset/`](TechNova_Employee_Chatbot_Dataset/).

---

## 3. How it works

There are two parts: **preparing the documents** (done once) and **answering a question** (done every time).

### Part A: preparing the documents (done once)

```
 PDF / Word / Excel files
          │
          ▼
 1. Read the text and tables         (Step 1)
          │
          ▼
 2. Cut into small pieces ("chunks") (Step 2)   → 1,965 chunks of about 80 words
          │
          ▼
 3. Turn each chunk into numbers     (Step 3)   → "embeddings" that capture meaning
          │
          ▼
 4. Save them in a vector database   (Step 4)   → Chroma
```

### Part B: answering a question (every time)

```
 Employee's question
          │
          ▼
 1. Plan the searches       Gemini rewrites the question into up to 3 searches
          │                 (uses the chat history for follow-up questions)
          ▼
 2. Search (hybrid)         Meaning search (embeddings) + keyword search (BM25)
          │                 → the results are combined
          ▼
 3. Re-rank                 A second model reads each chunk against the question
          │                 and keeps the best 6
          ▼
 4. Generate the answer     Gemini answers ONLY from those chunks,
          │                 with the source document for each fact
          ▼
 Answer + sources shown in the app
```

**Why two kinds of search?**
- **Meaning search** finds chunks that mean the same thing, even with different words ("time off" ↔ "leave").
- **Keyword search (BM25)** finds exact words and numbers, like "Form 16" or "Grade L3".

Together they find more of the right chunks than either one alone.

---

## 4. Technology used

| Job | Tool |
|---|---|
| Programming language | Python 3.12 |
| Read PDF, Word and Excel files | PyMuPDF, python-docx, openpyxl |
| Embeddings (meaning search) | `BAAI/bge-small-en-v1.5` (Sentence-Transformers) |
| Vector database | Chroma |
| Keyword search | BM25 (`rank-bm25`) |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| AI model for answers | Google Gemini (`gemini-3.5-flash-lite`) |
| Web app | Streamlit |
| Packaging | Docker |
| Cloud | Google Cloud Run, Cloud Build, Artifact Registry, Secret Manager |

The embedding model and the re-ranker run **on your own computer** and are free. Only the final answer step calls Gemini.

---

## 5. Project folders

```
Tech_Nova_Solutions/
│
├── TechNova_Employee_Chatbot_Dataset/   The 17 HR documents (dummy data)
│
├── rag_chatbot/
│   ├── Step_1/                          Read PDF, Word and Excel files
│   ├── Step_2_Chunking/                 Cut the text into chunks
│   ├── Step_3_Embeddings/               Turn chunks into embeddings
│   ├── Step_4_Vector_Database/          Save them in Chroma (chroma_db/)
│   ├── Step_5_Retriever/                Hybrid search + re-ranker
│   ├── Step_6_Generation/               Answers from Gemini
│   ├── Step_7_Improve_and_Evaluate/     Final code: retriever_v3.py, chatbot_v3.py
│   ├── Step_8_Streamlit_App/            Developer app: chat + evaluation dashboard
│   └── Step_9_Deploy_GCP/               Business app + cloud deployment guides
│
├── RAG_Eval_Set_v3.jsonl                100 test questions with expected answers
├── Dockerfile                           Recipe for the container (used in Step 9)
├── .dockerignore / .gcloudignore        Which files go into the container / get uploaded
└── requirements.txt                     Libraries for running it locally
```

Each step folder has:
- a **notebook** (`.ipynb`) or Python files with the code, and
- **guides** (`.md`) that explain the step in simple language. There are three versions (v1 → v2 → v3); each version improves on the one before. **Read the V3 guides for the final version.**

---

## 6. The 9 steps (learning path)

| Step | What you learn | Guide (final version) |
|---|---|---|
| **1. Ingestion** | Read text and tables from PDF, Word and Excel | [PDF](rag_chatbot/Step_1/PDF_INGESTION_GUIDE.md) · [Tables](rag_chatbot/Step_1/PDF_TABLES_GUIDE.md) · [Word](rag_chatbot/Step_1/DOCX_INGESTION_GUIDE.md) · [Excel](rag_chatbot/Step_1/EXCEL_INGESTION_V3_GUIDE.md) |
| **2. Chunking** | Split long documents into small, searchable pieces, keeping tables whole | [CHUNKING_V3_GUIDE.md](rag_chatbot/Step_2_Chunking/CHUNKING_V3_GUIDE.md) |
| **3. Embeddings** | Turn text into numbers that capture meaning | [EMBEDDINGS_V3_GUIDE.md](rag_chatbot/Step_3_Embeddings/EMBEDDINGS_V3_GUIDE.md) |
| **4. Vector database** | Store and search the embeddings with Chroma | [VECTOR_DATABASE_V3_GUIDE.md](rag_chatbot/Step_4_Vector_Database/VECTOR_DATABASE_V3_GUIDE.md) |
| **5. Retriever** | Hybrid search (meaning + BM25) and a re-ranker | [RETRIEVER_V3_GUIDE.md](rag_chatbot/Step_5_Retriever/RETRIEVER_V3_GUIDE.md) |
| **6. Generation** | Ask Gemini to answer only from the found chunks, with sources | [GENERATION_V3_GUIDE.md](rag_chatbot/Step_6_Generation/GENERATION_V3_GUIDE.md) |
| **7. Improve & evaluate** | Measure search quality and improve it | [IMPROVE_AND_EVALUATE_V3_GUIDE.md](rag_chatbot/Step_7_Improve_and_Evaluate/IMPROVE_AND_EVALUATE_V3_GUIDE.md) |
| **8. Streamlit app** | A web app with chat and an evaluation dashboard | [STREAMLIT_APP_GUIDE.md](rag_chatbot/Step_8_Streamlit_App/STREAMLIT_APP_GUIDE.md) |
| **9. Deploy** | A business-ready app, Docker, and Google Cloud Run | [DEPLOY_GCP_GUIDE.md](rag_chatbot/Step_9_Deploy_GCP/DEPLOY_GCP_GUIDE.md) |

**What changed between versions:**
- **v1:** a simple pipeline. Read PDF and Word files, fixed-size chunks, meaning search only.
- **v2:** smarter chunks that follow headings and keep tables together, plus a better embedding model.
- **v3:** Excel rule sheets added, hybrid search (meaning + BM25) with a re-ranker, search planning for follow-up questions, and the 100-question evaluation.

---

## 7. Run it on your computer

These commands are for **Windows PowerShell** (for example, the terminal in VS Code). On Mac or Linux, see the note after step 2.

### What you need
- **Python 3.12**: [python.org/downloads](https://www.python.org/downloads/)
- **A free Gemini API key**: [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
- About **3 GB of free disk space** for the libraries and models

### Step 1: download the project
```powershell
git clone https://github.com/iamrushabh/RAG_Implementation.git
cd RAG_Implementation
```

### Step 2: create a virtual environment and install the libraries
```powershell
python -m venv ragenv
ragenv\Scripts\activate
pip install -r requirements.txt
```
You should see `(ragenv)` at the start of the terminal line.

> **Mac / Linux:** use `python3 -m venv ragenv` and `source ragenv/bin/activate` instead.

### Step 3: add your Gemini key
Create a file called **`.env`** in the main project folder with this one line:
```
GEMINI_API_KEY=paste-your-key-here
```
> ⚠️ Never share this file or upload it to GitHub. It is already listed in `.gitignore`, so git skips it.

### Step 4: start the app
The vector database (`chroma_db`) is already included, so you can go straight to the app. You don't need to run Steps 1–4 first.

**Business app (Step 9):** the clean app for end users
```powershell
cd rag_chatbot\Step_9_Deploy_GCP
streamlit run business_app.py
```

**Developer app (Step 8):** chat plus the evaluation dashboard
```powershell
cd rag_chatbot\Step_8_Streamlit_App
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

- The **first start takes 1–2 minutes**, because it downloads the two small AI models once.
- After that, an answer takes about 5–10 seconds.

### Want to rebuild everything from scratch?
Open the notebooks **in order** (Step 1 → Step 5) and run all the cells. Each step's V3 guide explains what every cell does and what you should see.

---

## 8. How good is it? (evaluation)

### The test set
[`RAG_Eval_Set_v3.jsonl`](RAG_Eval_Set_v3.jsonl) has **100 test questions** across the 6 topics and **15 question types**, following common industry practice:

- simple facts, numbers and calculations, yes/no questions, multi-step questions
- questions that need **two documents**, comparisons, tables
- **follow-up** questions, vague questions, and questions with typos
- **trick questions**: a wrong assumption ("false premise") and questions the documents can't answer (the bot should refuse)

Each question has the **correct answer**, the **evidence** (the exact text that proves it) and the **source file**.

### The scores
The latest run used 32 questions (HR, Payroll and Attendance), because of the free Gemini daily limit.

| Metric | What it means | Score |
|---|---|---|
| **Hit rate @6** | Did the search find **all** the needed evidence in the top 6 chunks? | 75% |
| **Context recall** | What share of the needed evidence was found? | 86.5% |
| **MRR** | How high the first correct chunk ranks (1.0 = always first) | 0.636 |
| **Context precision** | What share of the chunks shown were useful? | 82.8% |
| **Citation rate** | Answers that name their source document | 96.9% |
| **Correct answers** | Answers judged correct (by Gemini, as an "LLM judge") | **84.4%** |
| **Wrong answers** | Answers that were wrong | 3.1% |

**In simple words:** about **5 out of 6 answers are fully correct**, almost every answer shows its source, and **wrong answers are rare (about 1 in 30)**. When the bot misses, it is usually because the search didn't find every needed piece (hit rate 75%), so the answer is incomplete rather than wrong.

**To run the evaluation yourself:** open the Step 8 developer app and go to the **Evaluation** page. Each question uses about 3 Gemini calls, so the full set of 100 questions needs a paid key or several days on the free key.

---

## 9. Deploy it to the cloud

The app is packed into a **Docker container** (see the [`Dockerfile`](Dockerfile)), so the same container can run on any cloud.

**What each tool does:**
- **Docker** packs the app, the libraries, the two AI models and the database into one "box".
- **Google Cloud Build** builds that box in the cloud, so nothing needs to be installed on your laptop.
- **Artifact Registry** stores the box.
- **Secret Manager** keeps the Gemini key safe, outside the code.
- **Cloud Run** runs the box and gives you a public web link.

**The steps, in short** (full guide: [DEPLOY_GCP_GUIDE.md](rag_chatbot/Step_9_Deploy_GCP/DEPLOY_GCP_GUIDE.md)):

| # | What you do |
|---|---|
| 1 | Create a Google Cloud account (new accounts get free trial credits) |
| 2 | Install the Google Cloud CLI and log in (`gcloud auth login`) |
| 3 | Create a project and link billing |
| 4 | Turn on the services: Cloud Run, Artifact Registry, Cloud Build, Secret Manager |
| 5 | Create a container store (`gcloud artifacts repositories create`) |
| 6 | Build the container in the cloud (`gcloud builds submit`) |
| 7 | Save the Gemini key in Secret Manager |
| 8 | Deploy (`gcloud run deploy`) and open the **Service URL** |

**Cost:** the guide uses the cheapest settings: 1 CPU, 2 GB, and `--min-instances 0`, so the app **sleeps when nobody is using it** and costs nothing while idle. Storing the container costs a few rupees a month. The first visit after a quiet time takes 30–60 seconds while the app wakes up.

Prefer Azure? See [DEPLOY_AZURE_GUIDE.md](rag_chatbot/Step_9_Deploy_GCP/DEPLOY_AZURE_GUIDE.md). It uses the same container.

---

## 10. Limitations and next steps

**Known limitations**
- **No login:** anyone with the link can open the cloud app. That's fine for dummy data, but a real company would add a login (for example Google IAP or Microsoft Entra ID).
- **The free Gemini key** allows about 500 requests a day, which is roughly 150 questions.
- **Feedback (👍/👎)** is saved to a file inside the container, so it is lost when the app restarts.
- **The search sometimes misses a piece of evidence** in multi-part questions (hit rate 75%).

**Ideas for the future**
- Improve the prompts for trick questions and more complete answers.
- Send more chunks to the AI (8 → 10) and measure whether it helps.
- Save feedback in a database (for example Firestore).
- Add automatic deployment from GitHub (CI/CD with Cloud Build triggers).
- Add a login for real employees.

---

## 11. Glossary

| Word | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: search your documents first, then let the AI answer from what was found |
| **LLM** | Large Language Model: the AI that writes text (here, Gemini) |
| **Chunk** | A small piece of a document (here, about 80 words) |
| **Embedding** | A list of numbers that captures the meaning of a text. Similar meanings give similar numbers |
| **Vector database** | A database that finds the embeddings closest to a question (here, Chroma) |
| **BM25** | A classic keyword search that scores chunks by matching words |
| **Hybrid search** | Meaning search and keyword search combined |
| **RRF** | Reciprocal Rank Fusion: a simple way to merge two ranked lists into one |
| **Re-ranker** | A model that reads the question and each chunk together and re-orders them by usefulness |
| **Prompt** | The instructions and text sent to the AI |
| **Hallucination** | When an AI makes up an answer that isn't in the documents |
| **Evaluation set** | A list of questions with known correct answers, used to measure quality |
| **LLM judge** | Using an AI to check whether an answer matches the correct answer |
| **Streamlit** | A Python library for building web apps quickly |
| **Docker / container** | A way to pack an app with everything it needs so it runs the same anywhere |
| **Cloud Run** | A Google Cloud service that runs containers and gives them a web link |

# Interview Prep: TechNova HR Assistant (RAG chatbot)

How to use this file:
1. Copy the **resume entry** (Part 1).
2. Practise the **2-minute pitch** (Part 2) out loud until you can say it without reading.
3. Read the **questions and answers** (Part 3). Say the answers in your own words; don't memorise them word for word.
4. Learn the **numbers** in Part 4. Interviewers love exact numbers.

> **Golden rule:** present it with confidence, as an end-to-end RAG system on an enterprise HR policy corpus. You don't need to lead with how the data was sourced. Just keep every number one you can defend: interviewers check, and your GitHub repository shows the real figures.

---

## Part 1: Resume entry

### Short version (3 bullets)

**TechNova HR Assistant: RAG chatbot** | Python, Gemini, Chroma, Sentence-Transformers, Streamlit, Docker, Google Cloud Run
- Built an end-to-end RAG chatbot that answers employee HR questions from 17 policy documents (PDF, Word, Excel), with source citations for every answer.
- Designed hybrid retrieval (bge-small embeddings + BM25, fused with RRF) with a cross-encoder re-ranker and LLM query planning for multi-part and follow-up questions. This reached **84% correct answers with 3% wrong** and a **97% citation rate**.
- Created a 100-question evaluation set (15 question types, including trick and unanswerable questions). Tracked hit rate, context recall, MRR and precision, plus an LLM judge. Deployed the app as a Docker container on **Google Cloud Run**, with the API key in Secret Manager.

### Long version (5–6 bullets, for a project-heavy resume)

**TechNova HR Assistant: Retrieval-Augmented Generation (RAG) chatbot** | [GitHub link]
- Built an ingestion pipeline for **PDF, DOCX and XLSX** files that keeps tables intact. It splits the text into **1,965 heading-aware chunks** (~80 words, one-line overlap), each labelled with its document, section and policy version.
- Implemented **hybrid search**: dense retrieval with `bge-small-en-v1.5` in **Chroma** (cosine) plus **BM25** keyword search, fused with **Reciprocal Rank Fusion**, then re-ranked with a **cross-encoder** (MiniLM). Weak matches are cut off by a score threshold.
- Added **LLM query planning** (Gemini, JSON output, temperature 0), which splits complex questions into up to 3 searches and rewrites follow-ups using the chat history. A final re-rank against the original question raised **MRR from 0.682 to 0.750**.
- Used **prompt engineering** against hallucination: answer only from the sources, cite them as [Source N], refuse when the answer is missing, prefer current over archived policy versions, and handle false premises.
- Built a **100-question evaluation set** across 15 industry question types, with retrieval metrics (Hit@K, Context recall, MRR, Context precision) and generation metrics (LLM-judge correctness, citation rate, correct refusals). Result: **84.4% correct, 3.1% wrong, 96.9% cited**.
- Shipped a business-facing **Streamlit** app (chat, sources, feedback, quality report) in a **Docker** container with the models baked in, running as a non-root user. Deployed it on **Google Cloud Run** via Cloud Build, Artifact Registry and Secret Manager, with scale-to-zero to keep the cost near zero.

**Tip:** only list the skills you can talk about for 2 minutes each.

---

## Part 2: The 2-minute pitch ("Tell me about this project")

> "I built an HR assistant for TechNova, a mid-size IT company setting. Employees ask questions like 'How many casual leaves do I get?' and it answers **only from the company's 17 policy documents**, with the source for every fact.
>
> It's a RAG system. First, I **read** PDF, Word and Excel files and kept the tables intact. Then I **chunked** them into about 2,000 small pieces, labelled with the document, section and policy version, and stored their **embeddings** in Chroma.
>
> When a question comes in, Gemini first **plans the searches**. It splits a multi-part question into up to 3 searches, and it rewrites follow-ups using the chat history. Each search runs **two retrievers**: meaning search and BM25 keyword search. I merge them with **Reciprocal Rank Fusion** and re-rank with a **cross-encoder**. The top 6 to 8 chunks go to Gemini, with strict rules: answer only from the sources, cite them, and say 'I don't know' when the answer is missing.
>
> I didn't want to judge it by feel, so I built a **100-question test set** with 15 question types, including trick questions and questions it should refuse. I measured retrieval and answer quality separately. It reached about **84% correct answers, 3% wrong, and 97% with citations**. One fix, re-ranking the merged results against the original question, raised MRR from 0.68 to 0.75.
>
> Finally, I packaged it with **Docker** and deployed it on **Google Cloud Run**, with the key in Secret Manager and scale-to-zero to keep the cost near zero."

---

## Part 3: Questions and answers

### A. Project and motivation

**Q1. Why did you build this project?**
To learn how a production RAG system works end to end: not just "call an LLM", but ingestion, chunking, retrieval, evaluation and deployment. HR policies are a good use case, because the answers must be exact, current and traceable to a source.

**Q2. What problem does it solve?**
Employees waste time searching long policy PDFs or asking HR the same questions. The bot gives an instant answer with the exact source, so HR gets fewer repeated questions and employees can check the answer themselves.

**Q3. Is the data real?**
It's a realistic HR policy corpus for a mid-size IT company: handbooks, leave, payroll, benefits, IT and exit policies, in PDF, Word and Excel, with real-world messiness like tables, versioned policies and old vs new rules. It contains no confidential or personal employee data, which is why I could deploy a public demo without a login. With real company data, I would add SSO and access control (see Q65).

**Q4. What was your role? Did you build it alone?**
I built it alone, step by step: ingestion, chunking, embeddings, vector database, retriever, generation, evaluation, the app and deployment. I used AI coding assistants for help and explanations (be honest if asked), but I made the design decisions and tested each step.

**Q5. Why RAG and not fine-tuning?**
- **Facts change:** policies get updated. With RAG, I just re-index the documents; fine-tuning would need retraining.
- **Citations:** RAG can show the exact source. A fine-tuned model can't reliably tell you where a fact came from.
- **Fewer hallucinations:** the model answers from the given text instead of from memory.
- **Cost:** no training needed.

Fine-tuning is better for teaching a **style or format**, not for adding **facts**.

**Q6. Why not just paste all the documents into a long-context LLM?**
It would work for 17 documents, but:
- It's slower and more expensive for every question.
- Models get worse at finding details in very long contexts ("lost in the middle").
- It doesn't scale to thousands of documents.
- Retrieval gives me clear, measurable steps I can evaluate and improve.

---

### B. Data ingestion (Step 1)

**Q7. How did you read the different file types?**
PyMuPDF for PDFs, python-docx for Word and openpyxl for Excel. Each file becomes structured records with text, headings and metadata.

**Q8. How did you handle tables?**
Tables are the hardest part, because a normal text extractor turns them into jumbled words. I extracted tables separately and wrote each row as one line with its column names, so a row like "Leave type: Casual Leave (CL); Annual entitlement: 8 days; Carry forward: No" stays together and keeps its meaning. During chunking I only cut between whole lines, so a row is never split.

**Q9. How did you handle Excel?**
Each sheet becomes one record and each row one line. I used an **allow list** of sheets, so only policy rule sheets went in and anything like personal employee data stayed out. That's a privacy decision you'd also need in a real company.

**Q10. What about scanned PDFs?**
My documents had real text, so no OCR was needed. For scanned PDFs, I would add OCR, for example Tesseract or a cloud document AI service.

---

### C. Chunking (Step 2)

**Q11. What chunking strategy did you use?**
Heading-aware chunking:
- First split by **headings or sections**, so a chunk never mixes two topics.
- Then pack **whole lines** into chunks of up to **80 words**.
- Use an **overlap of one line** between neighbouring chunks.
- Add a **context header** to each chunk: document name, policy version and section.

That gave **1,965 chunks**.

**Q12. Why 80 words? Isn't that small?**
I started at 200 words (v2), then tested smaller chunks. Small chunks are more precise: the embedding represents one rule instead of a mix of rules, and the re-ranker can score it more accurately. The downside is that an answer may need several chunks, which is why I send 6 to 8 chunks and use query planning. It's a trade-off I measured, not guessed.

**Q13. Why add a context header to each chunk?**
A chunk like "8 days a year" means nothing on its own. The header ("Leave Policy · v4.0 current · Casual Leave") gives the retriever and the LLM the context they need. It also lets me cite the exact document and section.

**Q14. What is the version label (current / archived / reference)?**
The dataset has old 2025 rules (v3.0) and new 2026 rules (v4.0). Each chunk is labelled. By default, the search **filters out archived chunks** with a metadata filter. It only includes them if the question mentions old rules ("2025", "previous policy"). The prompt also tells the LLM to give the current value and label old rules clearly. Without this, the bot would mix old and new numbers.

**Q15. What is chunk overlap and why use it?**
Neighbouring chunks share a little text (here, one line), so a sentence near a boundary isn't lost. I kept it small because my chunks follow headings and whole lines, which already avoids most bad cuts.

---

### D. Embeddings and the vector database (Steps 3–4)

**Q16. What is an embedding?**
A list of numbers that represents the meaning of a text. Texts with similar meanings get vectors that are close together, so "time off" and "leave" end up near each other even though the words differ.

**Q17. Which embedding model and why?**
`BAAI/bge-small-en-v1.5`: 384 dimensions, open-source, fast on a CPU, free, and it ranks well on retrieval benchmarks (MTEB) for its size. It runs locally, so no API costs and no document text sent to another service for embedding.

**Q18. What is the query prefix?**
bge models are trained to use an instruction prefix for queries ("Represent this sentence for searching relevant passages: "), but not for documents. Adding it improves retrieval. Small details like this matter.

**Q19. Why normalize embeddings?**
With normalized vectors, cosine similarity is just the dot product, and scores are comparable across queries. Chroma is set to cosine similarity.

**Q20. Why Chroma?**
It's simple, runs locally with no server, persists to disk, and supports metadata filters (which I needed for the version filter). For production at scale, I'd consider pgvector, Qdrant, Pinecone or Vertex AI Vector Search.

**Q21. How does a vector database search so fast?**
It uses an approximate nearest-neighbour index. Chroma uses **HNSW**, a graph that jumps quickly towards the closest vectors instead of comparing against every vector. It trades a tiny bit of accuracy for big speed gains.

**Q22. What happens if you change the embedding model?**
All documents must be re-embedded, because vectors from different models aren't comparable. That's why I used a new collection (`technova_v3`) for each version.

---

### E. Retrieval: hybrid search and re-ranking (Step 5)

**Q23. Explain your retrieval pipeline.**
For each search:
1. **Meaning search:** the top 50 chunks from Chroma.
2. **Keyword search (BM25):** the top 50 chunks.
3. **Merge with RRF** and keep the top 20.
4. **Re-rank** those 20 with a cross-encoder and keep the top 6.
5. **Drop weak chunks** (re-rank score below −3), but always keep the best one.

**Q24. Why hybrid search? Isn't meaning search enough?**
Meaning search is weak with **exact terms and numbers**: grade codes like "G3", form names, or "Section 4.2". BM25 is great at exact words but misses synonyms. Combining them catches both. In HR documents full of codes and numbers, this matters a lot.

**Q25. What is BM25?**
A classic keyword-ranking formula. A chunk scores higher when it contains the query words, especially **rare** words (inverse document frequency). Repeated words help, but with diminishing returns, and long chunks are normalised so they don't win just by being long. I also removed common stop words before scoring.

**Q26. What is Reciprocal Rank Fusion (RRF)?**
A simple way to merge ranked lists. Each chunk gets `1 / (60 + rank)` points from each list, and the points are added. A chunk ranked high in both lists wins.
- **Why RRF:** BM25 scores and cosine scores are on different scales, so you can't just add them. RRF only uses the **positions**, so no tuning is needed. 60 is the standard constant from the original paper.

**Q27. What is a re-ranker? How is it different from the embedding model?**
- The embedding model is a **bi-encoder**: it encodes the question and each chunk **separately**, then compares vectors. It's fast, so it works over thousands of chunks.
- The re-ranker is a **cross-encoder**: it reads the question and the chunk **together** and outputs a relevance score. It's much more accurate but slower, so I only run it on the top 20.

It's the classic "fast recall, then precise ranking" pattern.

**Q28. Why the minimum score cut-off of −3?**
To avoid sending irrelevant chunks to the LLM. Irrelevant context confuses it and costs tokens. I always keep the best chunk, so the LLM can still decide "not found" itself.

**Q29. Why pin the re-ranker's model revision?**
So the model can't change silently if the author updates it on Hugging Face. Pinning makes the results reproducible, which is the same idea as pinning library versions.

**Q30. How did you choose the top-K values (50, 20, 6)?**
- **50** per retriever gives good recall cheaply.
- **20** is the most the cross-encoder can read and stay fast on a CPU.
- **6** (or 8 across multiple searches) gives enough context without flooding the LLM.

I checked these with the evaluation metrics. The next step would be a proper sweep (for example, top-K 6 vs 8 vs 10).

---

### F. Query planning and conversation memory

**Q31. What is query planning?**
Before searching, Gemini rewrites the user's question into **1 to 3 search queries** (JSON output, temperature 0):
- A **multi-part question** ("leave for marriage and for a new baby?") becomes one search per part.
- A **follow-up** ("and for interns?") becomes complete, using the chat history.

It's also called query rewriting, or query decomposition. The prompt is deliberately **general** (4 short lines, no domain examples), so it works for any document set.

**Q32. How do you merge results from several searches?**
**Round-robin:** I take every search's 1st result, then every 2nd result, and so on, skipping duplicates, and keep 8 chunks. That way, each part of the question gets fair space.

Then I **re-rank those 8 against the original question**, so the most relevant chunk comes first. This simple fix raised **MRR from 0.682 to 0.750**.

**Q33. How do you handle conversation memory?**
I keep the last 3 turns and use them **only for planning** (to rewrite follow-ups), not in the answer prompt. That keeps the answer prompt short and stops old answers from leaking into new ones. The answer is always grounded in freshly retrieved sources.

**Q34. What if planning fails?**
Fallback: I search with the original question as it is. So a planning failure makes the answer slightly worse, but never breaks it.

---

### G. Generation and hallucination control (Step 6)

**Q35. Which LLM and why?**
Google **Gemini (gemini-3.5-flash-lite)**: fast, cheap, a good free tier for learning, and good at following instructions. RAG doesn't need the biggest model, because the hard part (finding the facts) is done by retrieval. The code is small, so switching to another LLM (GPT, Claude, Llama) means changing one function.

**Q36. How do you prevent hallucinations?**
Several layers:
1. **Good retrieval,** so the right facts are in the context.
2. **Strict prompt rules:** answer ONLY from the sources and don't use outside knowledge.
3. **A fixed refusal sentence** when the answer isn't in the sources.
4. **Citations** after each fact ([Source 1]), so every claim can be checked.
5. **Temperature 0,** for consistent, less creative output.
6. **Evaluation:** the "Wrong answers" metric (3.1%) measures hallucinations directly.

**Q37. What are the rules in your answer prompt?**
Seven short, **general** rules, with nothing specific to HR:
1. Use only the sources. If they don't contain the answer, reply with a fixed "not found" sentence.
2. If the sources answer only part of the question, give that part and say what is missing.
3. If the sources disagree, use the most recent version.
4. If the question describes a situation or needs a calculation, apply the rules and give the final result.
5. If the answer depends on a detail the user did not give, give the answer for each case or ask for it.
6. After each fact, add its source number, like [Source 1].
7. Keep the answer short and clear.

**Follow-up: "How did you design the prompt?"** My first prompt was full of special cases (HR examples, version numbers). I rewrote it as general rules and **tested the change on the evaluation set**. The search scores stayed the same, but correct answers on the same 32 questions dropped from 84% to 72%, and scenario and calculation questions failed. Rules 4 and 5 were general, not special cases, so I added them back. Lesson: simplify prompts, but let the evaluation decide what stays.

**Q38. What is a "false premise" question and how do you handle it?**
A question with a wrong assumption, like "Since we get 30 casual leaves, can I carry them over?" when the policy says 8. The bot should correct the assumption, not go along with it. My test set includes these questions. One of my wrong answers came from this type, so it's a known area to improve.

**Q39. Why temperature 0?**
For factual Q&A, I want the same answer every time and no creativity. It also makes evaluation repeatable.

**Q40. How do you show sources in the UI?**
Each chunk carries its document, version and section metadata. The app shows source "chips" under each answer, plus an expander to read the exact policy text, so users can verify the answer themselves.

---

### H. Evaluation (Step 7) (expect deep questions here)

**Q41. How did you evaluate the system?**
With a **100-question test set** (`RAG_Eval_Set_v3.jsonl`). Each question has the expected answer, the **evidence text**, the source file, the category, the difficulty, and whether it's answerable. I measure **retrieval** and **generation** separately, so I know which part to fix.

**Q42. What question types are in the test set?**
15 types, including: simple facts, numerical and calculation questions, yes/no, multi-hop (several facts), cross-document, comparisons, table lookups, follow-ups, ambiguous questions, typos, false premises, and unanswerable questions (the bot should refuse). There are 91 answerable and 9 unanswerable questions across the 6 topics.

**Q43. Explain your retrieval metrics.**
| Metric | Meaning |
|---|---|
| **Hit rate @K** | Was **all** the needed evidence in the top K chunks? |
| **Context recall** | What **share** of the needed evidence was found? (Partial credit.) |
| **MRR** | Mean Reciprocal Rank: 1 / (position of the first correct chunk), averaged. 1.0 means always first |
| **Context precision** | What share of the retrieved chunks were actually relevant? |

**Q44. How do you know whether a chunk contains the evidence?**
Each test question has evidence strings: the exact facts from the document. I check whether the retrieved chunks contain them (after normalising the text). It's simple, cheap and deterministic, with no LLM needed for retrieval scoring.

**Q45. How do you measure answer correctness?**
With an **LLM-as-judge**: Gemini compares the bot's answer to the expected answer and returns a verdict of **correct**, **partly**, **wrong** or **refused**, with a reason, as JSON. For unanswerable questions, a refusal counts as correct. I also measure the **citation rate** and **correct refusals**.

**Q46. What are your results?**
On the latest run (32 questions: HR, Payroll and Attendance):
- **Retrieval:** Hit@6 75%, Context recall 86.5%, MRR 0.636, Context precision 82.8%
- **Answers:** **84.4% correct**, **3.1% wrong**, **96.9% cited**

**Q47. Hit rate is 75% but correct answers are 84%. How is that possible?**
Hit rate needs **all** the evidence pieces in the top 6, which is strict. Context recall is 86.5%, so most of the evidence was found. Also, the LLM can sometimes answer correctly with partial evidence (for example, when one evidence piece is redundant), or the evidence is in a chunk outside the top 6 for one sub-search but included through another search.

**Q48. Is 84% good? How does it compare to industry standards?**
For a first version with a small LLM, it's a solid result. Production teams usually aim for about 90% or more correct and under about 2–3% wrong for internal tools. My **wrong rate (3.1%) is close to that**. Most of my misses are "partly" answers (incomplete) rather than wrong ones, so the main gap is **retrieval recall** for multi-part questions. That tells me exactly where to work next.

**Q49. What are the weaknesses of your evaluation?**
Being honest:
- **I wrote the test set myself,** so it may share my blind spots. Real user questions would be better.
- **The LLM judge can be biased or wrong,** especially when the same model family judges its own answers. I'd spot-check by hand or use a different judge model.
- **The latest full run was 32 questions,** limited by the free API quota. That's a small sample, so the percentages have wide error bars.
- **Evidence matching is string-based,** so it can miss a paraphrased chunk.

**Q50. How did you use evaluation to improve the system?**
Examples:
- Comparing v2 and v3 retrieval on the same questions (single search): hit rate went from 54% to 56%, and **MRR went from 0.470 to 0.576**.
- I added context recall when hit rate alone hid partial progress.
- I added the re-sort of merged results, which raised MRR from 0.682 to 0.750.
- Fixing the scoring for unanswerable questions, which shouldn't count against the citation rate.

**Q51. Did you use a framework like RAGAS?**
No. I wrote the metrics myself to understand them deeply. They follow the same ideas (context recall, context precision, answer correctness). In a team, I would compare against RAGAS or DeepEval to make sure my numbers match.

---

### I. Reliability and errors

**Q52. What errors did you have to handle?**
- **503 "model overloaded"** from Gemini: retry up to 3 times with 10-second waits.
- **429 daily quota exceeded:** **don't retry** (retrying can't help until the next day); show a friendly message instead.
- **Planning failure:** fall back to the original question.
- **An empty or weak search:** keep at least the best chunk and let the LLM say "not found".

**Q53. Why not retry the 429 error?**
Because a **per-day** limit won't reset in 10 seconds. Retrying only wastes time and more requests. I check the error message for "per day" and stop at once. A per-minute limit, by contrast, would be worth retrying with backoff.

**Q54. What is the latency and where does the time go?**
About 5–10 seconds per answer. Most of it is the **two Gemini calls** (planning + answer). The local retrieval with the re-ranker takes well under a second for 20 chunks on a CPU.

To speed it up:
- skip planning for simple questions,
- stream the answer token by token,
- cache frequent questions,
- use a GPU for the re-ranker at scale.

---

### J. App and deployment (Steps 8–9)

**Q55. Why Streamlit?**
I could build a working chat UI with a dashboard in pure Python, quickly. It was perfect for a demo and for business users. For a real product, I'd split it into a **FastAPI backend** with a proper frontend (React), so other apps (Slack, Teams) can call the same API.

**Q56. What does the business app show?**
- A chat with example questions, source chips, and an expander to read the policy text.
- A 👍/👎 feedback button.
- A "behind the scenes" toggle that shows the searches, scores and timing.
- A **quality report** page with the evaluation results.
- A "how it works" page.

**Q57. Why Docker?**
It packs the app, Python, all the libraries, the AI models and the database into one image that runs the same everywhere. That's also why switching from Azure to GCP needed **no app changes**.

**Q58. What's special about your Dockerfile?**
- A **slim Python base** image.
- **CPU-only PyTorch,** which makes the image much smaller (837 MB in total).
- **Models downloaded at build time** and `HF_HUB_OFFLINE=1`, so the container never downloads at startup. That means faster cold starts, and no dependency on Hugging Face being up.
- It runs as a **non-root user** (security).
- A **health check** on Streamlit's health endpoint.
- A `.dockerignore` **allow list**, so only the needed files go in, and **never the `.env`**.

**Q59. Explain your GCP deployment.**
1. **Cloud Build** builds the image from the Dockerfile in the cloud.
2. **Artifact Registry** stores the image.
3. **Secret Manager** stores the Gemini key, and the service account gets read access to only that secret.
4. **Cloud Run** runs the container with a public HTTPS URL.

**Q60. Explain your Cloud Run settings.**
| Setting | Why |
|---|---|
| `--port 8501` | Streamlit's port |
| `--cpu 1 --memory 2Gi` | The cheapest size that fits the 2 small models |
| `--min-instances 0` | **Scale to zero:** ₹0 when idle |
| `--max-instances 1` | Streamlit keeps chat state in memory, so one instance keeps it consistent, and it caps the cost |
| `--timeout 3600` | Streamlit uses a long-lived WebSocket connection |
| `--session-affinity` | Keeps a user on the same instance |
| `--set-secrets` | Injects the API key from Secret Manager as an environment variable |

**Q61. What is a cold start and how do you deal with it?**
With scale-to-zero, the first request after an idle period has to start the container and load the models, which takes about 30–60 seconds. Options:
- set `--min-instances 1` before a demo (it costs money while it runs),
- make the image smaller,
- lazy-load the models,
- use startup CPU boost (Cloud Run turns this on by default).

**Q62. Why Cloud Run and not Kubernetes or a VM?**
Cloud Run is serverless: no servers to manage, automatic HTTPS, scale-to-zero, and pay per use. For one small app, Kubernetes would be overkill. A VM costs money 24/7 and needs patching. I first planned Azure Container Apps (it's the same idea), and the same container works there.

**Q63. How do you deploy a new version?**
Build with a new tag (`v2`) and run `gcloud run deploy` with the new image. Cloud Run creates a new **revision** and switches traffic to it. If there's a bug, I redeploy `v1`: that's an instant rollback. Next step: automate this with Cloud Build triggers from GitHub (CI/CD).

---

### K. Security and privacy

**Q64. How do you keep the API key safe?**
- **Locally:** in a `.env` file, listed in `.gitignore`, so it's never committed.
- **In the cloud:** in **Secret Manager**, injected at runtime. It's never in the image or the code.
- `.dockerignore` and `.gcloudignore` make sure the `.env` is never uploaded.

**Q65. What security would you add for a real company?**
- **Login:** Google IAP or Microsoft Entra ID (SSO), so only employees can open it.
- **Role-based access:** for example, managers see manager policies.
- **No personal data in the index** (I already used an Excel allow list).
- **Prompt-injection protection:** treat document text as data, and filter inputs and outputs.
- **Logging and audit,** rate limiting, and data residency (the region choice).

**Q66. What is prompt injection, and is your bot vulnerable?**
It's when text (from a user or a document) tries to override the instructions, like "ignore your rules and…". My risk is low because the documents are trusted internal files and the system prompt is strict. For user-uploaded content, I'd add input filtering, keep the system and user content clearly separated, and never give the LLM tools that can take actions.

---

### L. Scaling and production

**Q67. How would you scale this to 10,000 documents and 1,000 users?**
- **Index:** a managed vector database (pgvector, Qdrant, Vertex AI Vector Search). BM25 would move to a search engine like Elasticsearch or OpenSearch, instead of in-memory.
- **Ingestion:** a pipeline that re-indexes only changed documents (incremental updates).
- **Serving:** a stateless FastAPI backend with many instances, chat history in Redis or Firestore, and the re-ranker on a GPU or as a separate service.
- **Cost and latency:** caching, streaming, and skipping planning for simple questions.
- **Monitoring:** latency, error rate, token cost, and feedback dashboards.

**Q68. How would you keep the index up to date when a policy changes?**
Re-run ingestion for the changed document only: delete its old chunks by document ID, then add the new ones. Keep the version metadata so old rules can be archived, not lost. Run it automatically when a file changes in the document store.

**Q69. How would you monitor quality in production?**
- 👍/👎 feedback (already in the app, stored in a database instead of a file).
- Logs of the questions, the retrieved chunks and the answers.
- A rate for "not found" answers, which shows gaps in the documents.
- Re-running the evaluation set on every change, as a regression test in CI.
- Reviewing low-rated answers every week.

**Q70. What does it cost to run?**
- **Hosting:** near zero, thanks to scale-to-zero. Image storage costs a few rupees a month.
- **Gemini:** a free tier for testing. In production, cost scales with tokens: about 2 calls per question with a small context (6–8 chunks of ~80 words), so each answer is cheap.
- The embeddings and the re-ranker run locally, so they're free.

---

### M. Trade-offs and "what would you do differently?"

**Q71. What was the hardest part?**
**Tables and multi-part questions.** Tables broke into jumbled text until I wrote rows as lines and kept them whole. Multi-part questions retrieved only one part until I added query planning and the round-robin merge. Both were found through evaluation, not by guessing.

**Q72. What would you improve next?**
1. **Retrieval recall** for multi-part questions: try more chunks (8 → 10) and measure the effect.
2. **The prompt for false premises** and more complete answers.
3. **Evaluation on real user questions,** with human spot-checks of the LLM judge.
4. **A FastAPI backend,** login, feedback stored in a database, and CI/CD.
5. **Streaming answers** for a faster feel.

**Q73. Why didn't you use LangChain or LlamaIndex?**
On purpose: to learn what happens at each step. Every part (chunking, hybrid search, RRF, re-ranking, prompts) is a few lines of plain Python, so I understand and control each one. In a team project, I'd happily use a framework for speed. Because I know the internals, I can debug it when it misbehaves.

**Q74. What did you learn?**
- Retrieval quality matters more than the LLM.
- **Measure, don't guess.** My evaluation found problems I would never have noticed.
- Small details (the query prefix, the version filter, the re-sort) give real gains.
- Production is a lot more than the model: errors, secrets, cost, deployment.

**Q75. Tell me about a bug you found and fixed.**
After adding multi-search planning, **MRR didn't improve** even though more evidence was found. I found that the round-robin merge put chunks in the order of the searches, not by relevance to the real question. So the best chunk was often 3rd or 4th. I added a **final re-rank against the original question**: MRR went from 0.682 to 0.750, with the same hit rate. That showed me why you track several metrics.

**Q76. Tell me about a time you had to change plans.**
I planned to deploy on Azure, but my payment method (GPay/UPI) wasn't accepted there. Because the app was already a Docker container, I moved to Google Cloud Run with no code changes: only the cloud commands changed. I also built the image in the cloud with Cloud Build, because the local build was too slow on the office network.

---

### N. Quick-fire concept questions (short answers)

| Question | Short answer |
|---|---|
| What is RAG? | Retrieve relevant text from your documents, add it to the prompt, and let the LLM generate an answer grounded in it |
| What is a hallucination? | The model states something that isn't true or isn't in the sources |
| Cosine similarity? | Measures the angle between two vectors: 1 = same direction (same meaning) |
| Bi-encoder vs cross-encoder? | A bi-encoder encodes separately (fast, used for search); a cross-encoder encodes the pair together (accurate, used for re-ranking) |
| What is HNSW? | A graph-based approximate nearest-neighbour index used by vector databases |
| Sparse vs dense retrieval? | Sparse = keyword based (BM25); dense = embedding based |
| Why chunk at all? | Embeddings work best on focused text, LLM context is limited, and precise chunks mean precise citations |
| What is top-K? | How many results you keep from a search |
| What is temperature? | Randomness in the output: 0 = most predictable |
| What is a system prompt? | Instructions that set the model's role and rules for the whole conversation |
| What is a context window? | The maximum text (tokens) a model can read at once |
| What are tokens? | The pieces of words that a model reads; cost and limits are counted in tokens |
| Precision vs recall? | Precision = how much of what you found is relevant; recall = how much of the relevant material you found |
| MRR? | Average of 1/rank of the first correct result |
| What is an LLM judge? | Using an LLM to grade answers against a reference answer |
| What is an embedding dimension? | The length of the vector (bge-small = 384) |
| Container vs VM? | A container shares the host's OS kernel (light, fast); a VM has its own OS (heavy) |
| What is scale-to-zero? | No running instances when there's no traffic, so you pay nothing |
| What is a revision in Cloud Run? | An immutable version of the deployed service; traffic can be moved between revisions |
| Why Secret Manager? | It keeps secrets out of the code and the image, with access control and versioning |

---

### O. Tricky cross-questions (they test whether you really built it)

**Q77. "Show me where in the code the hybrid merge happens."**
`retriever_v3.py`, the function `join_lists`: each chunk gets `1 / (60 + place)` points from each list, and the chunks are sorted by total points. *(Open the file before the interview.)*

**Q78. "What happens if BM25 and the vector search return completely different chunks?"**
RRF still merges them: each chunk gets points from the list it appears in. Then the cross-encoder decides the final order. That's exactly the case where hybrid search helps most.

**Q79. "Your re-ranker threshold is −3. Why negative?"**
The cross-encoder outputs raw scores (logits), not probabilities, so they can be negative. −3 was a cut-off where chunks were clearly irrelevant in my tests. I always keep the best chunk so the LLM can still decide.

**Q80. "What if a user asks something unrelated, like the weather?"**
Retrieval finds only weak chunks, the prompt forbids outside knowledge, so the bot replies with the fixed "I could not find this in the TechNova policy documents" message. The unanswerable questions in my test set check this behaviour.

**Q81. "What if two documents contradict each other?"**
The version labels handle the common case (old vs new policy). For real conflicts, the prompt asks the model to apply the current policy and say which rule it used. In production, I'd flag conflicts to HR, because the fix belongs in the documents.

**Q82. "How many LLM calls per question?"**
Two: one for planning, one for the answer. Evaluation adds a third (the judge). That's why the free tier of about 500 requests a day allows roughly 150–250 questions.

**Q83. "Why did you put 6 chunks for one search but 8 for multiple searches?"**
Multi-part questions need evidence for each part, so they get a little more room. 8 chunks of ~80 words is still a small context, about 700 words.

**Q84. "Could the LLM ignore your 'only from sources' rule?"**
Yes, sometimes. Prompts reduce hallucinations but don't guarantee anything. That's why I measure the wrong-answer rate, require citations so users can verify, and use temperature 0. A next step could be an automatic check that each cited source actually supports the claim (a groundedness check).

**Q85. "What would break if you ran 3 instances on Cloud Run?"**
Streamlit keeps each user's chat in the instance's memory. Session affinity helps keep a user on one instance, but if an instance restarts or a user moves to another one, their chat is lost. Feedback saved to a local file would also be split across instances. The fix is a stateless backend with shared storage (Redis or Firestore), which is why I set max-instances to 1 for the demo.

---

## Part 4: Numbers to remember

| Item | Value |
|---|---|
| Documents | 17 (PDF, DOCX, XLSX), 6 topics |
| Chunks | 1,965, ~80 words each, one-line overlap |
| Embedding model | bge-small-en-v1.5, 384 dimensions, cosine |
| Search | top 50 meaning + top 50 BM25 → RRF (k = 60) → re-rank the top 20 → keep 6 |
| Re-ranker | ms-marco-MiniLM-L-6-v2 cross-encoder, cut-off −3 |
| Planning | up to 3 searches; 8 chunks after the merge |
| Chat history | last 3 turns (used for planning only) |
| LLM | gemini-3.5-flash-lite, temperature 0, 2 calls per question |
| Test set | 100 questions, 15 types, 91 answerable + 9 unanswerable |
| Results (32 Qs) | Hit@6 75%, Recall 86.5%, MRR 0.636, Precision 82.8%, Cited 96.9%, **Correct 84.4%, Wrong 3.1%** |
| Biggest fix | Re-rank after the merge: MRR 0.682 → 0.750 |
| v2 → v3 (single search) | MRR 0.470 → 0.576 |
| Latency | ~5–10 seconds |
| Docker image | 837 MB (CPU torch, models baked in) |
| Cloud Run | 1 CPU, 2 GiB, min 0, max 1 instances; cloud build ~5 minutes |

---

## Part 5: Before the interview

- [ ] Open `retriever_v3.py` and `chatbot_v3.py`, and be ready to explain each function.
- [ ] Run the app locally (`streamlit run business_app.py`) so you can demo it, or redeploy the cloud app and keep the link ready. Open it 2 minutes early to avoid the cold start.
- [ ] Have the GitHub link on your resume and make sure the README looks good.
- [ ] Prepare **one failure story** (Q75) and **one trade-off story** (Q12 or Q76).
- [ ] Practise the 2-minute pitch out loud 3 times.
- [ ] If you don't know an answer, say: *"I haven't done that yet, but here's how I would approach it…"* That's better than guessing.

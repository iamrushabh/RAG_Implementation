"""
Download the 2 models while the container is BUILT, so the app never downloads anything when it starts.
The names must be the same as in Step_7_Improve_and_Evaluate/retriever_v3.py.
"""
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"

SentenceTransformer(EMBEDDING_MODEL)
CrossEncoder(RERANK_MODEL, max_length=512, revision=RERANK_REVISION)
print("Both models downloaded.")

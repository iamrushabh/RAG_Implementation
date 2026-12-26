"""
ANSWER = give the retrieved chunks to an LLM (Gemini) and let it write the answer.

The SAME prompt is used for all 3 RAG methods, so only the chunks differ.
The API key is read from the .env file in the project folder:
    GEMINI_API_KEY=your-key
Without a key, the app still shows the retrieved chunks, just no answer.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

LLM_MODEL = "gemini-3.5-flash-lite"
NO_ANSWER = "I could not find this in the TechNova policy documents. Please contact HR."

ANSWER_PROMPT = f"""You answer questions using only the sources given to you.
1. Use only the sources. If they do not contain the answer, reply exactly: "{NO_ANSWER}"
2. If the sources answer only part of the question, give that part and say what is missing.
3. If the sources disagree, use the most recent version.
4. If the question describes a situation or needs a calculation, apply the rules and give the final result.
5. If the answer depends on a detail the user did not give, give the answer for each case or ask for it.
6. After each fact, add its source number, like [Source 1].
7. Keep the answer short and clear."""

load_dotenv(Path(__file__).parent.parent / ".env")
API_KEY = os.getenv("GEMINI_API_KEY")
gemini = genai.Client(api_key=API_KEY) if API_KEY else None


def has_llm():
    """True if a Gemini API key was found."""
    return gemini is not None


def build_sources(chunks):
    """The chunks as numbered sources: [Source 1] (Leave_Policy.pdf, page 3) ..."""
    return "\n\n".join(
        f"[Source {number}] ({chunk['source']}, page {chunk['page']})\n{chunk['text']}"
        for number, chunk in enumerate(chunks, start=1)
    )


def answer(question, chunks):
    """Ask Gemini to answer the question using only these chunks."""
    if not has_llm():
        raise RuntimeError("No GEMINI_API_KEY found in the .env file.")
    response = gemini.models.generate_content(
        model=LLM_MODEL,
        contents=f"Sources:\n\n{build_sources(chunks)}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(system_instruction=ANSWER_PROMPT, temperature=0),
    )
    return (response.text or "").strip() or NO_ANSWER

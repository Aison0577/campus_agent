"""
Step 4b: Generation: Gemini writes the answer from the retrieved chunks.

This is the "G" in RAG. The full flow for one question:

    question --retrieve--> top chunks --build_prompt--> prompt --Gemini--> answer

The key idea is GROUNDING: we don't ask Gemini "what do you know about
this campus?" (it knows nothing, the campus is fictional, so it would
make things up). We paste the retrieved chunks into the prompt and tell it
to answer ONLY from them, and to say so when the answer isn't there.

Two parts of the request:
  - system instruction: the rules (who you are, use only the context, be brief)
  - user prompt:        the context chunks + the question

Try it from the repo root (needs campus.db and GEMINI_API_KEY):
    python -m agent.answerer
    python -m agent.answerer "Can I bring a guest to my dorm?"
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from google.genai import types

from rag.embedder import get_client
from rag.retriever import Retriever, SearchResult

load_dotenv()

# Fast and cheap, plenty for "read these chunks and answer". Bigger models
# (e.g. gemini-3.8-flash) can be set in .env, but are sometimes overloaded.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """You are the campus assistant for Northbridge Institute of Technology (NIT).

Rules:
- Answer ONLY with facts from the CONTEXT in the user's message. Never use outside knowledge.
- If the context does not contain the answer, say you don't have that information,
  and point to a relevant office or contact if the context mentions one.
- Be concise and friendly: 1-4 sentences, or a short list when listing several items.
- Give exact details (times, prices, room numbers, extensions) exactly as written in the context.
"""


@dataclass
class Answer:
    text: str                     # what Gemini wrote
    sources: list[SearchResult]   # the chunks it was given (show them to the user!)
    prompt: str                   # the exact prompt sent, handy for learning and debugging


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Paste the retrieved chunks and the question into one prompt."""
    context = "\n\n".join(f"[Source {i}: {r.chunk.section}]\n{r.chunk.text}" for i, r in enumerate(results, 1))
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}"


def gemini_generate(system: str, prompt: str) -> str:
    """Send one request to the Gemini chat model and return its text."""
    response = get_client().models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,  # low = stick to the facts, little creativity
        ),
    )
    # response.text can be None (e.g. the reply was blocked), so fall back to "".
    return (response.text or "Sorry, I couldn't generate an answer.").strip()


def answer_question(question: str, retriever: Retriever, top_k: int = 3, generate_fn=gemini_generate) -> Answer:
    """
    The whole RAG pipeline for one question: retrieve -> build prompt -> generate.
    `generate_fn` is swappable so tests can use a fake instead of Gemini.
    """
    results = retriever.search(question, top_k=top_k)
    prompt = build_prompt(question, results)
    text = generate_fn(SYSTEM_PROMPT, prompt)
    return Answer(text=text, sources=results, prompt=prompt)


if __name__ == "__main__":
    import sys

    retriever = Retriever()
    questions = sys.argv[1:] or [
        "What time does the library close on Saturday?",
        "Where can I swim, and do I have to pay?",
        "I feel stressed, who can I talk to?",
        "Who is the president of France?",     # NOT in the context: should refuse
    ]
    print(f"Model: {CHAT_MODEL}\n")
    for question in questions:
        answer = answer_question(question, retriever)
        print(f"Q: {question}")
        print(f"A: {answer.text}")
        print("   sources:", ", ".join(f"{r.chunk.section} ({r.score:.2f})" for r in answer.sources))
        print()

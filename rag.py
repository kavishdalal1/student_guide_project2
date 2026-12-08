import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from vectorstore import index_pdf, search, PDF_PATH

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

GEN_MODEL = "gemini-3.5-flash"   # same model name that worked in main.py
N_RESULTS = 4

INSTRUCTIONS = """You answer questions using ONLY the numbered context provided.

Rules:
- Use only facts found in the context. Do not use outside knowledge.
- You may apply formulas or methods shown in the context to do simple
  reasoning or arithmetic, but say that you are doing so.
- Cite the context items you used like [1] or [2] after each claim.
- If the context does not contain what is needed to answer, reply exactly:
  "I couldn't find this in the notes."
- Keep the answer concise."""


def build_context(hits):
    """Turn retrieved chunks into one numbered, page-labelled string."""
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(f"[{i}] (page {hit['page']})\n{hit['text']}")
    return "\n\n".join(parts)


def answer(question):
    """Retrieve chunks, ask Gemini, return (answer_text, hits)."""
    hits = search(question, n_results=N_RESULTS)
    context = build_context(hits)

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=f"Context:\n{context}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=INSTRUCTIONS,
            temperature=0,  # keeps answers consistent between runs
        ),
    )
    return response.text, hits


def main():
    index_pdf(PDF_PATH)  # skips automatically if already indexed

    while True:
        question = input("\nAsk something (press Enter to quit): ").strip()
        if not question:
            break

        text, hits = answer(question)

        print("\n" + text)

        pages = sorted({hit["page"] for hit in hits})
        print("\nRetrieved from pages:", ", ".join(str(p) for p in pages))


if __name__ == "__main__":
    main()
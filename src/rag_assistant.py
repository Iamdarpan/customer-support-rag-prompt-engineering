"""Small, inspectable RAG baseline with optional live OpenAI generation."""
import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Dict

ROOT = Path(__file__).resolve().parents[1]

def load_knowledge_base() -> List[Dict[str, str]]:
    with (ROOT / "data" / "faq_knowledge_base.json").open(encoding="utf-8") as f:
        return json.load(f)

def tokenize(text: str):
    stopwords = {"the", "and", "for", "with", "that", "this", "what", "when", "where", "how", "who", "can", "you", "are", "have", "has", "does", "do", "my", "your", "from", "into", "after", "before"}
    return {word.lower() for word in re.findall(r"[a-zA-Z0-9]+", text)
            if len(word) > 2 and word.lower() not in stopwords}

def retrieve(query: str, documents: List[Dict[str, str]], top_k: int = 3):
    """Rank FAQ entries by simple token overlap; intentionally explainable baseline."""
    q = tokenize(query)
    scored = []
    for doc in documents:
        terms = tokenize(doc["title"] + " " + doc["text"])
        overlap = len(q & terms)
        score = overlap / max(1, len(q))
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"score": round(score, 3), **doc} for score, doc in scored[:top_k] if score >= 0.25]

def build_prompt(query: str, retrieved: List[Dict[str, str]]) -> str:
    system = (ROOT / "prompts" / "system_prompt.txt").read_text(encoding="utf-8")
    context = "\n\n".join(
        f"[{d['id']}] {d['title']}: {d['text']}" for d in retrieved
    ) or "No relevant knowledge-base content was retrieved."
    return (
        f"SYSTEM INSTRUCTIONS:\n{system}\n\n"
        f"KNOWLEDGE CONTEXT:\n{context}\n\n"
        f"USER QUESTION:\n{query}\n\nASSISTANT ANSWER:"
    )

def generate_live(prompt: str) -> str:
    """Optional OpenAI adapter. Requires OPENAI_API_KEY and openai package."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt to use live generation.") from exc
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before using --live.")
    client = OpenAI()
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=prompt
    )
    return response.output_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    docs = load_knowledge_base()
    retrieved = retrieve(args.question, docs)
    prompt = build_prompt(args.question, retrieved)
    print("RETRIEVED DOCUMENTS:")
    for d in retrieved:
        print(f"- {d['id']} (score={d['score']}): {d['title']}")
    if args.live:
        print("\nANSWER:\n" + generate_live(prompt))
    else:
        print("\nOFFLINE MODE: no LLM call was made.")
        print("Inspect the prompt below or run with --live after configuring an API key.\n")
        print(prompt)

if __name__ == "__main__":
    main()

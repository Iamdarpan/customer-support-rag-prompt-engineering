"""Retrieval and prompt-behavior baseline evaluation."""
import json
from pathlib import Path
from src.rag_assistant import load_knowledge_base, retrieve, build_prompt

ROOT = Path(__file__).resolve().parents[1]

def main():
    cases = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))
    docs = load_knowledge_base()
    passed = 0
    print("PROMPT / RETRIEVAL REGRESSION REPORT")
    print("=" * 42)
    for case in cases:
        results = retrieve(case["question"], docs)
        ids = {d["id"] for d in results}
        retrieval_ok = case["expected_doc_id"] in ids if case["expected_doc_id"] else not results
        prompt = build_prompt(case["question"], results)
        fallback_ok = ("I don't have enough information" in prompt) if case["expect_fallback_instruction"] else True
        ok = retrieval_ok and fallback_ok
        passed += int(ok)
        print(f"{'PASS' if ok else 'CHECK'} | {case['id']} | retrieved={sorted(ids)}")
    print(f"\nBaseline checks passed: {passed}/{len(cases)}")
    print("Note: this validates retrieval and prompt instructions, not factual quality of a live model answer.")

if __name__ == "__main__":
    main()

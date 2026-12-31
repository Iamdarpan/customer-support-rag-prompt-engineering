# Customer Support RAG Assistant — Prompt Engineering & LLM Evaluation

A portfolio project demonstrating prompt design, retrieval-augmented generation (RAG),
grounded answering, prompt iteration, and a lightweight evaluation workflow.

## What it demonstrates
- A structured system prompt that instructs an LLM to answer only from retrieved context.
- Simple document chunking and keyword-based retrieval (transparent baseline retriever).
- Provider-agnostic prompt construction with an optional OpenAI API adapter.
- Test cases for answerability, grounding, and refusal when context is insufficient.
- A small evaluation harness that reports retrieval coverage and checks model outputs
  against expected behaviors.

> This is an independent portfolio project, not client or employer work. The included
> offline mode demonstrates retrieval and prompt construction without requiring an API key.
> Live LLM answers require your own API key and are not bundled.

## Project structure
```text
.
├── data/faq_knowledge_base.json
├── prompts/system_prompt.txt
├── src/rag_assistant.py
├── src/evaluate.py
├── tests/test_cases.json
├── .env.example
├── requirements.txt
└── README.md
```

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key only if you want live LLM responses.
Never commit `.env` or expose API keys.

## Run offline
```bash
python -m src.rag_assistant "How long do I have to return an item?"
python -m src.evaluate
```
Offline mode returns retrieved context and the final prompt so you can inspect exactly
what the model would receive.

## Run with an LLM
Set `OPENAI_API_KEY` in your environment, then:
```bash
python -m src.rag_assistant "How long do I have to return an item?" --live
```
The API adapter uses the OpenAI Python SDK. Review current model availability and
pricing before running live requests.

## Evaluation approach
The test set checks:
1. Whether the relevant knowledge-base item is retrieved.
2. Whether the question is answerable from the supplied context.
3. Whether the prompt requires an explicit "I don't have enough information" response
   when context is missing.

The automated evaluation is a transparent baseline, not a substitute for human review.
For real deployment, expand the test set, measure faithfulness and answer relevance,
review failure cases, and run regression tests after every prompt change.

## Prompt iteration notes
- Version 1: general helpful assistant instruction.
- Version 2: added context-only grounding, explicit uncertainty, and concise answers.
- Version 3 (current): added instruction hierarchy, no unsupported policy claims,
  and an explicit fallback when retrieval has no relevant evidence.

## Responsible use
Use synthetic/sample FAQ content only. Do not add personal, confidential, or customer data.

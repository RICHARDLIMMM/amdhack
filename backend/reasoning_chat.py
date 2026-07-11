"""
Same pattern as reasoning.py, but for the CHATBOT specifically -- takes
a user question + the top matching evidence chunks (from rag_index.py,
possibly spanning multiple calls) and asks Gemma to answer using ONLY
that evidence, citing which call/timestamp it came from.
"""
import os
import json
from openai import OpenAI

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
MODEL = "accounts/ilyas-dev2021-p92o2y/deployments/hfb7e8n8"  # your specific Gemma 3 12B deployment -- REMEMBER to stop/delete when done testing ($7/hr)


def get_client():
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("Set FIREWORKS_API_KEY first.")
    return OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)


CHAT_PROMPT = """You are a financial analyst assistant answering questions about
earnings calls. You are given a user's question and several transcript
excerpts retrieved as potentially relevant evidence, each tagged with
which call and timestamp it came from.

RULES:
- Only use the evidence given below. Do not invent facts, quotes, or numbers not present in it.
- Always cite which call and timestamp your answer is based on.
- If the evidence doesn't actually answer the question, say so explicitly rather than guessing.
- Keep the answer to 2-4 sentences.

Question: "{question}"

Evidence:
{evidence_block}

Respond with ONLY valid JSON in this exact format:
{{"answer": "...", "evidence_cited": ["...", "..."], "sources": [{{"call_id": "...", "timestamp": "..."}}], "confidence": "CONFIRMED|LIKELY|CANNOT_DETERMINE"}}
"""


def generate_chat_answer(question, evidence_chunks):
    client = get_client()

    evidence_block = "\n".join(
        f'- [{e["call_id"]}, {e["label"]}]: "{e["text"]}"' for e in evidence_chunks
    )

    prompt = CHAT_PROMPT.format(question=question, evidence_block=evidence_block)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=300,
    )

    raw = response.choices[0].message.content.strip()

    # Some models (Gemma included) wrap JSON output in markdown code fences
    # despite instructions not to -- strip those before parsing.
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"answer": raw, "evidence_cited": [], "sources": [], "confidence": "PARSE_ERROR"}

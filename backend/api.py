"""
The actual backend Dodoo's frontend talks to. Two main endpoints:

GET  /calls                  -> list of available demo calls
GET  /calls/{call_id}        -> full data contract for the Audio analysis page
POST /chatbot                -> question in, cited answer out (searches ALL calls)

Run with: uvicorn api:app --reload --port 8000
"""
import os
import json
import glob
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from insights import build_insights
from rag_index import MultiCallIndex

app = FastAPI(title="AlphaStream Omni API")

# Allow the frontend (running on a different port/domain) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend URL before demo day
    allow_methods=["*"],
    allow_headers=["*"],
)

CALLS_DIR = "../data/calls"  # shared location, also where pipeline output gets dropped after tagging
_calls_cache = {}
_search_index = None


def load_calls():
    """
    Loads every call JSON in CALLS_DIR. Each file is expected to look like:
    {
      "call_id": "PLTR_Q1_2026",
      "company": "Palantir Technologies",
      "call_date": "2026-05-05",
      "segments": [ ...your audio_pipeline output... ]
    }
    """
    global _search_index
    _search_index = MultiCallIndex()

    for filepath in glob.glob(os.path.join(CALLS_DIR, "*.json")):
        with open(filepath) as f:
            call_data = json.load(f)
        _calls_cache[call_data["call_id"]] = call_data
        _search_index.add_call(call_data["call_id"], call_data["company"], call_data["segments"])

    if _calls_cache:
        _search_index.build()


@app.on_event("startup")
def startup():
    os.makedirs(CALLS_DIR, exist_ok=True)
    load_calls()


@app.get("/calls")
def list_calls():
    """Powers the call-selector dropdown on the frontend."""
    return [
        {"call_id": c["call_id"], "company": c["company"], "call_date": c["call_date"]}
        for c in _calls_cache.values()
    ]


@app.get("/calls/{call_id}")
def get_call(call_id: str):
    """Returns the full data contract for one call's Audio analysis page."""
    if call_id not in _calls_cache:
        raise HTTPException(status_code=404, detail=f"Call '{call_id}' not found")

    call = _calls_cache[call_id]
    segments = call["segments"]
    insights = build_insights(segments)

    return {
        "company": call["company"],
        "call_date": call["call_date"],
        "summary": call.get("summary", "Summary not yet generated."),
        "key_figures": insights["key_figures"],
        "sentiment_trend": insights["sentiment_trend"],
        "flagged_moments": insights["flagged_moments"],
        "risk_score": insights["risk_score"],
        "sentiment_delta": insights["sentiment_delta"],
        "signal_strength": insights["signal_strength"],
        "pipeline_log": insights["pipeline_log"],
        "context_metadata": insights["context_metadata"],
        "system_config": {
            "model": "Whisper large-v3",
            "prosody": "librosa",
            "sentiment": "FinBERT",
            "fusion": "AlphaStream fusion + Gemma reasoning",
        },
        "segments": segments,
    }


class ChatbotRequest(BaseModel):
    question: str


@app.post("/chatbot")
def chatbot(req: ChatbotRequest):
    """
    Searches across ALL loaded calls for relevant evidence, then (once
    FIREWORKS_API_KEY is set) sends that evidence + the question to
    Gemma for a cited answer. Falls back to raw evidence if no API key
    is set yet, so this endpoint is testable before that's wired up.
    """
    if _search_index is None or not _calls_cache:
        raise HTTPException(status_code=400, detail="No calls loaded yet.")

    evidence = _search_index.search(req.question, top_k=5)

    if not evidence:
        return {
            "answer": "I couldn't find anything relevant to that question in the loaded calls.",
            "evidence_cited": [],
            "confidence": "CANNOT_DETERMINE",
        }

    if os.environ.get("FIREWORKS_API_KEY"):
        # Reuse the same reasoning-generation pattern as reasoning.py --
        # real call to Gemma goes here once you're running with a real key
        from reasoning_chat import generate_chat_answer  # see reasoning_chat.py
        return generate_chat_answer(req.question, evidence)
    else:
        # No API key set yet -- return the raw evidence so the endpoint
        # is still testable end-to-end without Fireworks access
        return {
            "answer": f"[FIREWORKS_API_KEY not set -- showing raw evidence] Top match: \"{evidence[0]['text']}\"",
            "evidence_cited": [e["text"] for e in evidence[:2]],
            "confidence": "LIKELY",
            "sources": [{"call_id": e["call_id"], "timestamp": e["label"]} for e in evidence],
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

"""
The actual backend Dodoo's frontend talks to. Main endpoints:

GET  /calls                  -> list of available demo calls
GET  /calls/{call_id}        -> full data contract for the Audio analysis page
POST /calls/upload           -> upload a video, run the full pipeline, get the call back
POST /chatbot                -> question in, cited answer out (searches ALL calls)

Run with: uvicorn api:app --reload --port 8000
"""
import os
import sys
import json
import glob
import shutil
import re
from datetime import datetime, date

from dotenv import load_dotenv
load_dotenv()  # actually loads FIREWORKS_API_KEY etc. from a .env file in the
                # current working directory (or a parent) -- without this call,
                # python-dotenv being installed does nothing on its own, and
                # os.environ.get("FIREWORKS_API_KEY") below silently returns
                # None unless you `export`ed it manually in the shell first.

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from insights import build_insights
from rag_index import MultiCallIndex
from company_graph import build_company_graph

# pipeline/ and scripts/ live as siblings of backend/, not on sys.path by default
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(_ROOT, "pipeline"))
sys.path.append(os.path.join(_ROOT, "scripts"))

from main import run_pipeline          # pipeline/main.py
from tag_call import tag_call          # scripts/tag_call.py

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


def _fallback_reasoning(seg):
    text = (seg.get("text") or "").strip()
    signal = seg.get("signal", "HOLD_NEUTRAL")
    evidence = []
    if text:
        evidence.append(text[:180])

    prosody = []
    if seg.get("pitch_mean_hz") is not None:
        prosody.append(f"pitch_mean={seg['pitch_mean_hz']} Hz")
    if seg.get("energy_mean") is not None:
        prosody.append(f"energy_mean={seg['energy_mean']}")
    if prosody:
        evidence.append(", ".join(prosody))

    return {
        "explanation": (
            f"{signal} was produced from the segment text"
            + (" and available prosody features" if prosody else "")
            + "."
        ),
        "evidence_cited": evidence,
        "confidence": seg.get("confidence", "CANNOT_DETERMINE"),
    }


def _clean_segment_for_response(seg):
    cleaned = dict(seg)
    reasoning = cleaned.get("reasoning")
    if isinstance(reasoning, dict):
        explanation = str(reasoning.get("explanation", ""))
        if (
            "Reasoning call failed" in explanation
            or "Model not found" in explanation
            or reasoning.get("confidence") in {"PARSE_ERROR", "CANNOT_DETERMINE"}
        ):
            cleaned["reasoning"] = _fallback_reasoning(cleaned)
    return cleaned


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
    segments = [_clean_segment_for_response(seg) for seg in call["segments"]]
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


@app.get("/calls/{call_id}/company-graph")
def get_company_graph(call_id: str):
    """
    Detects which company this call is about (or uses the call's tagged
    `company` field if present) and returns the supplier/customer/
    competitor/exchange/index/financial graph -- verified SEC EDGAR figures
    where a real source exists, everything else clearly tagged
    LLM_ESTIMATE_UNVERIFIED. Powers the company-graph panel in the UI.
    """
    if call_id not in _calls_cache:
        raise HTTPException(status_code=404, detail=f"Call '{call_id}' not found")

    call = _calls_cache[call_id]
    try:
        return build_company_graph(call["segments"], tagged_company_name=call.get("company"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Company graph lookup failed: {e}")


RAW_VIDEOS_DIR = "../data/raw_videos"


def _slugify_call_id(company: str, call_date: str) -> str:
    """PLTR-style id fallback, e.g. 'Palantir Technologies' + '2026-05-05' -> PALANTIR_TECHNOLOGIES_2026_05_05"""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", company).strip("_").upper()
    return f"{slug}_{call_date.replace('-', '_')}"


@app.post("/calls/upload")
def upload_call(
    file: UploadFile = File(...),
    company: str = Form(...),
    call_date: str = Form(default=None),
    call_id: str = Form(default=None),
    whisper_size: str = Form(default="base"),
):
    """
    Full pipeline in one request: save the uploaded video -> extract audio ->
    transcribe -> prosody -> sentiment -> fuse -> tag -> load into the cache.
    Runs synchronously, so the request blocks until it's done (fine for a
    hackathon demo; for real use you'd move this to a background task).

    Form fields (multipart/form-data):
      file          - the video file (required)
      company       - e.g. "Palantir Technologies" (required)
      call_date     - "YYYY-MM-DD" (optional, defaults to today)
      call_id       - e.g. "PLTR_Q1_2026" (optional, auto-generated if omitted)
      whisper_size  - tiny/base/small/medium/large-v3 (optional, default "base")
    """
    call_date = call_date or date.today().isoformat()
    call_id = call_id or _slugify_call_id(company, call_date)

    # 1. Save the uploaded video to data/raw_videos/
    os.makedirs(RAW_VIDEOS_DIR, exist_ok=True)
    ext = os.path.splitext(file.filename or "")[1] or ".mp4"
    video_path = os.path.join(RAW_VIDEOS_DIR, f"{call_id}{ext}")
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # 2. Run the full pipeline: audio extraction -> Whisper -> prosody ->
    #    FinBERT sentiment -> fusion (+ Gemma reasoning if FIREWORKS_API_KEY set)
    try:
        output_json = os.path.join(RAW_VIDEOS_DIR, f"{call_id}_pipeline_results.json")
        run_pipeline(video_path, output_json=output_json, whisper_size=whisper_size)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {e}")

    # 3. Tag it with metadata and drop it into data/calls/ (same as tag_call.py CLI)
    tag_call(output_json, call_id, company, call_date, output_dir=CALLS_DIR)

    # 4. Load it into the live cache + search index without restarting the server
    load_calls()

    # 5. Return the same shape as GET /calls/{call_id} so the frontend can render immediately
    return get_call(call_id)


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

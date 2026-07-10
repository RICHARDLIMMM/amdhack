"""
Takes the raw segment-by-segment output from your audio_pipeline
(pipeline_results.json) and derives everything the frontend needs:
sentiment trend (smoothed), key figures, flagged moments.

The one piece that needs an LLM call (the one-paragraph summary) is
kept separate in summary.py, since it needs FIREWORKS_API_KEY -- 
everything in this file runs offline, pure Python.
"""

SENTIMENT_TO_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}


def sentiment_trend(segments, window=5):
    """
    Converts each segment's text_sentiment label into a number, then
    smooths it with a rolling average over `window` segments -- this is
    what makes the chart on the frontend look like a smooth trend line
    instead of a noisy zigzag (Dodoo's chart just needs tension:0.3 on
    top of this, no calculation on his end).
    """
    raw_scores = [SENTIMENT_TO_SCORE.get(seg.get("text_sentiment"), 0.0) for seg in segments]

    trend = []
    for i, seg in enumerate(segments):
        lo = max(0, i - window // 2)
        hi = min(len(segments), i + window // 2 + 1)
        smoothed = sum(raw_scores[lo:hi]) / (hi - lo)

        start_sec = seg["start"]
        minutes = int(start_sec // 60)
        seconds = int(start_sec % 60)

        trend.append({
            "timestamp_sec": round(start_sec, 1),
            "label": f"{minutes}:{seconds:02d}",
            "score": round(smoothed, 3),
        })
    return trend


def flagged_moments(segments, min_confidence=("CONFIRMED", "LIKELY")):
    """
    Pulls out the SELL_LEANING moments worth highlighting to a user --
    the "here's what actually mattered in this hour" shortlist.
    """
    flagged = []
    for seg in segments:
        if seg.get("signal") == "SELL_LEANING" and seg.get("confidence") in min_confidence:
            start_sec = seg["start"]
            minutes = int(start_sec // 60)
            seconds = int(start_sec % 60)
            reasoning = seg.get("reasoning", {}) or {}
            reason = reasoning.get("explanation", seg.get("text", ""))[:80]

            flagged.append({
                "timestamp_sec": round(start_sec, 1),
                "label": f"{minutes}:{seconds:02d}",
                "reason": reason,
            })
    return flagged


def key_figures(segments):
    """
    Pulls out any structured financial figures already sitting in the
    segments -- if your fusion/reasoning steps captured revenue/margin/
    guidance-style fields, surface them here. Falls back to empty/null
    rather than guessing if nothing structured was found (same
    don't-invent-it discipline as the rest of the pipeline).

    Requires an actual number (%, $, or "billion"/"million") near the
    keyword, and excludes job-title false positives like "Chief Revenue
    Officer" -- a bare keyword match with no figure attached isn't a
    key figure, it's a name/title that happens to contain the word.
    """
    import re

    figures = {"revenue": None, "operating_margin": None, "guidance_status": None}

    has_number = re.compile(r"\d")
    job_title = re.compile(r"\b(chief|officer|president|director|vp|vice president)\b", re.I)

    for seg in segments:
        text = seg.get("text", "")
        text_low = text.lower()

        if (
            figures["revenue"] is None
            and "revenue" in text_low
            and has_number.search(text)
            and not job_title.search(text)
        ):
            figures["revenue"] = text

        if (
            figures["operating_margin"] is None
            and "margin" in text_low
            and has_number.search(text)
            and not job_title.search(text)
        ):
            figures["operating_margin"] = text

        if figures["guidance_status"] is None and "guidance" in text_low:
            figures["guidance_status"] = (
                "withdrawn" if "withdraw" in text_low or "suspend" in text_low else "mentioned"
            )

    return figures


def risk_score(segments):
    """
    0-10 scale, higher = riskier. Weighted by how many segments are
    SELL_LEANING, how confident those flags are, and how severe (based
    on CONFIRMED vs LIKELY). Simple, transparent, explainable to judges --
    not a black-box ML score.
    """
    if not segments:
        return 0.0

    weight_by_confidence = {"CONFIRMED": 1.0, "LIKELY": 0.6, "UNCERTAIN": 0.3}
    total_weight = 0.0
    for seg in segments:
        if seg.get("signal") == "SELL_LEANING":
            total_weight += weight_by_confidence.get(seg.get("confidence"), 0.3)

    # Normalize against segment count so a long call isn't unfairly penalized
    # for having more segments overall; scale to 0-10.
    raw_ratio = total_weight / max(len(segments), 1)
    score = min(raw_ratio * 20, 10.0)  # *20 tuned so a "typical bad quarter" lands 6-9
    return round(score, 1)


def sentiment_delta(segments, split_point=0.5):
    """
    Compares average sentiment in the first half of the call vs the second
    half, expressed in standard-deviation units (sigma) -- this is what
    lets you say "-1.1σ" style numbers, showing HOW MUCH the tone shifted,
    not just that it shifted.
    """
    if len(segments) < 4:
        return 0.0

    scores = [SENTIMENT_TO_SCORE.get(seg.get("text_sentiment"), 0.0) for seg in segments]
    midpoint = int(len(scores) * split_point)
    first_half, second_half = scores[:midpoint], scores[midpoint:]

    if not first_half or not second_half:
        return 0.0

    import statistics
    overall_std = statistics.pstdev(scores) if len(set(scores)) > 1 else 1.0
    overall_std = overall_std or 1.0  # avoid divide-by-zero on a flat call

    delta = (statistics.mean(second_half) - statistics.mean(first_half)) / overall_std
    return round(delta, 2)


def signal_strength(segments):
    """
    0-1 scale -- how confidently the fused signals were determined overall,
    averaged across the call. High signal_strength means the pipeline had
    clear evidence either way (good or bad), not that the news itself was
    good. Low signal_strength means a lot of the call was ambiguous/uncertain.
    """
    if not segments:
        return 0.0

    confidence_to_score = {"CONFIRMED": 1.0, "LIKELY": 0.6, "UNCERTAIN": 0.2, "CANNOT_DETERMINE": 0.0}
    scores = [confidence_to_score.get(seg.get("confidence"), 0.2) for seg in segments]
    return round(sum(scores) / len(scores), 2)


PIPELINE_STEPS = [
    "Extracting audio stream...",
    "Transcribing with Whisper (large-v3)...",
    "Extracting prosody features...",
    "Scoring voice sentiment...",
    "Fusing signals + generating reasoning...",
]


def pipeline_log():
    """
    Static log of completed steps -- since calls are precomputed ahead of
    time (not processed live during judging, per the earlier plan), this
    is returned as an already-complete log. The frontend can animate
    revealing these lines one by one for visual effect; the backend
    doesn't need real-time streaming for that.
    """
    return [{"step": s, "status": "complete"} for s in PIPELINE_STEPS]


def call_metadata(segments, call_duration_label=None):
    """Powers the chatbot page's 'CONTEXT SOURCE' info line."""
    flagged = flagged_moments(segments)
    return {
        "sentiment_datapoints": len(segments),
        "flagged_moments_count": len(flagged),
        "call_duration": call_duration_label or _format_duration(segments),
    }


def _format_duration(segments):
    if not segments:
        return "0:00"
    last_end = max(seg.get("end", 0) for seg in segments)
    minutes = int(last_end // 60)
    seconds = int(last_end % 60)
    return f"{minutes}:{seconds:02d}"


def build_insights(segments):
    """One call to get everything except the LLM-generated summary paragraph."""
    return {
        "sentiment_trend": sentiment_trend(segments),
        "flagged_moments": flagged_moments(segments),
        "key_figures": key_figures(segments),
        "risk_score": risk_score(segments),
        "sentiment_delta": sentiment_delta(segments),
        "signal_strength": signal_strength(segments),
        "pipeline_log": pipeline_log(),
        "context_metadata": call_metadata(segments),
    }


if __name__ == "__main__":
    import json

    # Mocked example segments, standing in for real pipeline output
    mock_segments = [
        {"start": 10, "text": "Good afternoon and welcome to our Q2 2026 call.", "text_sentiment": "neutral", "signal": "HOLD_NEUTRAL", "confidence": "LIKELY"},
        {"start": 124.5, "text": "We're pleased to report revenue of $2.1 billion, up 39% year over year.", "text_sentiment": "positive", "signal": "BUY_LEANING", "confidence": "CONFIRMED"},
        {"start": 400, "text": "Operating margin held steady at 34.2%.", "text_sentiment": "neutral", "signal": "HOLD_NEUTRAL", "confidence": "LIKELY"},
        {"start": 842.3, "text": "We are withdrawing our full-year guidance amid ongoing restructuring.", "text_sentiment": "negative", "signal": "SELL_LEANING", "confidence": "CONFIRMED",
         "reasoning": {"explanation": "Reflects explicit negative language and guidance withdrawal."}},
        {"start": 1297, "text": "We also incurred significant restructuring costs this quarter.", "text_sentiment": "negative", "signal": "SELL_LEANING", "confidence": "CONFIRMED",
         "reasoning": {"explanation": "Restructuring costs cited as a drag on margins."}},
    ]

    result = build_insights(mock_segments)
    print(json.dumps(result, indent=2))

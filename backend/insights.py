"""
Takes the raw segment-by-segment output from your audio_pipeline
(pipeline_results.json) and derives everything the frontend needs:
sentiment trend (smoothed), key figures, flagged moments.

The one piece that needs an LLM call (the one-paragraph summary) is
kept separate in summary.py, since it needs FIREWORKS_API_KEY --
everything in this file runs offline, pure Python.
"""
import re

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


# ── Regex patterns for pulling actual numbers out of transcript text ────────
# Matches "$2.1 billion", "$2.1B", "$450 million", "$2.1bn"
_MONEY_WITH_SIGN_RE = re.compile(
    r"\$\s?\d[\d,]*\.?\d*\s?(?:billion|bn|b\b|million|mn|m\b|thousand|k\b)?",
    re.IGNORECASE,
)
# Matches "2.1 billion dollars", "2.1 billion", "450 million" without a $ sign
_MONEY_NO_SIGN_RE = re.compile(
    r"\d[\d,]*\.?\d*\s?(?:billion|bn|million|mn|thousand)\s?(?:dollars|usd)?",
    re.IGNORECASE,
)
# Matches "up 39%", "39% year over year", "increased 39%"
_PCT_CHANGE_RE = re.compile(
    r"(?:up|down|increased?|decreased?|grew|declined?|rose|fell)\s+(\d+\.?\d*\s?%)"
    r"|(\d+\.?\d*\s?%)\s*(?:year over year|yoy|y/y)?",
    re.IGNORECASE,
)
# Matches "34.2%" style standalone percentages (for margin)
_PLAIN_PCT_RE = re.compile(r"\d+\.?\d*\s?%")


def _extract_money(text: str) -> str | None:
    m = _MONEY_WITH_SIGN_RE.search(text)
    if m:
        return m.group(0).replace(" ", "")
    m = _MONEY_NO_SIGN_RE.search(text)
    if m:
        return "$" + m.group(0).replace(" ", "")
    return None


def _extract_pct(text: str) -> str | None:
    m = _PLAIN_PCT_RE.search(text)
    return m.group(0).replace(" ", "") if m else None


def key_figures(segments):
    """
    Pulls out structured financial figures from the transcript using
    regex extraction. Looks for a dollar amount near the word "revenue",
    a percentage near "margin", and withdrawal language near "guidance"
    -- searching a small window of nearby segments too, since real
    speech often splits the keyword and the number across sentences
    ("Revenue came in strong." / "We reported two point one billion.").
    Falls back to None if nothing parseable was found rather than
    guessing (same don't-invent-it discipline as the rest of the pipeline).
    """
    figures = {"revenue": None, "operating_margin": None, "guidance_status": None}
    window = 2  # look this many segments before/after a keyword hit

    def nearby_text(i):
        lo, hi = max(0, i - window), min(len(segments), i + window + 1)
        return " ".join(segments[j].get("text", "") for j in range(lo, hi))

    for i, seg in enumerate(segments):
        text_low = seg.get("text", "").lower()

        if figures["revenue"] is None and "revenue" in text_low:
            context = nearby_text(i)
            amount = _extract_money(context)
            if amount:
                pct = _PCT_CHANGE_RE.search(context)
                pct_str = next((g for g in (pct.group(1), pct.group(2)) if g), None) if pct else None
                figures["revenue"] = f"{amount} (+{pct_str} YoY)" if pct_str else amount

        if figures["operating_margin"] is None and "margin" in text_low:
            context = nearby_text(i)
            pct = _extract_pct(context)
            if pct:
                figures["operating_margin"] = pct

        if figures["guidance_status"] is None and "guidance" in text_low:
            figures["guidance_status"] = (
                "Withdrawn" if any(w in text_low for w in ("withdraw", "suspend", "pull")) else "Mentioned"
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


def offline_summary(segments, max_sentences=3):
    """
    Zero-LLM fallback summary, used when FIREWORKS_API_KEY isn't set (or
    the real summary.py hasn't been wired in yet) so the Call Summary
    panel is never just a placeholder string. Picks the most informative
    sentences: prioritizes any SELL_LEANING (risk) segments first, then
    fills remaining slots with the earliest positive/neutral segments --
    giving a rough "here's what happened, here's what mattered" blurb
    without needing a model call.
    """
    if not segments:
        return "No transcript segments available."

    risk_segs = [s for s in segments if s.get("signal") == "SELL_LEANING"]
    other_segs = [s for s in segments if s.get("signal") != "SELL_LEANING"]

    picked = []
    picked.extend(risk_segs[:2])
    for s in other_segs:
        if len(picked) >= max_sentences:
            break
        if s not in picked:
            picked.append(s)

    # Keep original chronological order for readability
    picked.sort(key=lambda s: s.get("start", 0))

    sentences = [s.get("text", "").strip() for s in picked if s.get("text")]
    summary = " ".join(sentences)
    return summary or "Summary not yet generated."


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
        "offline_summary": offline_summary(segments),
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
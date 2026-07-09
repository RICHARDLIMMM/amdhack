"""
Combines text sentiment + prosody into ONE fused signal per segment.

Deliberately simple, transparent rule-based fusion (not a trained model)
-- easy to explain to judges, easy to debug, and avoids pretending we
have a validated ML model when we don't have time to properly train/
validate one in a week. This is an honest, defensible MVP approach.
"""

def fuse_segment(sentiment_result, prosody_result):
    """
    sentiment_result: {"label": "negative", "positive":..., "negative":..., "neutral":...}
    prosody_result: {"pitch_mean_hz":..., "pitch_std_hz":..., "energy_mean":..., ...}

    Returns a fused record with a signal (BUY/HOLD/SELL-leaning) and a
    confidence tag -- NEVER a bare number without confidence attached.
    """
    label = sentiment_result.get("label", "neutral")
    neg_score = sentiment_result.get("negative", 0.0)
    pos_score = sentiment_result.get("positive", 0.0)

    pitch_std = prosody_result.get("pitch_std_hz")
    prosody_available = pitch_std is not None

    # Base signal from TEXT sentiment (the more reliable half)
    if label == "negative" and neg_score > 0.6:
        base_signal = "SELL_LEANING"
    elif label == "positive" and pos_score > 0.6:
        base_signal = "BUY_LEANING"
    else:
        base_signal = "HOLD_NEUTRAL"

    # Prosody as a SECONDARY, weaker modifier -- never overrides text
    # sentiment on its own, only adds a flag when it's notably discordant
    # (e.g. calm words delivered with unstable pitch -- a real edge case
    # worth flagging to a human, not auto-deciding on).
    discordant_flag = False
    if prosody_available:
        # Threshold calibrated against first real test run (Palantir Q1 2026
        # call, tiny model): ordinary disclaimer/boilerplate speech showed
        # pitch_std in the 25-60Hz range without anything genuinely unusual
        # going on -- 25.0 was flagging normal speech variation as
        # "discordant" far too often. Raised to 45.0 to reduce false
        # positives. Keep re-checking this against more real calls --
        # this is a calibrated estimate, not a hard scientific threshold.
        high_pitch_variance = pitch_std > 45.0
        if base_signal in ("BUY_LEANING", "HOLD_NEUTRAL") and high_pitch_variance:
            discordant_flag = True

    # Confidence: how much do we actually trust this fused result?
    if not prosody_available:
        confidence = "LIKELY"  # text-only, prosody missing/undetermined
    elif discordant_flag:
        confidence = "UNCERTAIN"  # signals disagree, flag for human review
    else:
        confidence = "CONFIRMED"

    return {
        "signal": base_signal,
        "confidence": confidence,
        "discordant_tone_flag": discordant_flag,
        "text_sentiment": label,
        "prosody_available": prosody_available,
    }


def fuse_transcript(sentiment_segments, prosody_segments):
    """
    Both inputs are lists aligned by segment order (same transcript,
    same timestamps). Zips them together and fuses each pair.
    """
    fused = []
    for sent_seg, pros_seg in zip(sentiment_segments, prosody_segments):
        fusion = fuse_segment(sent_seg["sentiment"], pros_seg)
        fused.append({
            "start": sent_seg["start"],
            "end": sent_seg["end"],
            "text": sent_seg["text"],
            **fusion,
        })
    return fused


if __name__ == "__main__":
    import json

    # Mocked example inputs, standing in for real sentiment.py + prosody.py
    # output until you run those with normal internet access
    mock_sentiment = {"label": "negative", "positive": 0.05, "negative": 0.81, "neutral": 0.14}
    mock_prosody_calm = {"pitch_mean_hz": 104.4, "pitch_std_hz": 8.8}
    mock_prosody_stressed = {"pitch_mean_hz": 125.2, "pitch_std_hz": 31.0}

    print("Bad news + calm delivery:")
    print(json.dumps(fuse_segment(mock_sentiment, mock_prosody_calm), indent=2))

    print("\nBad news + stressed delivery:")
    print(json.dumps(fuse_segment(mock_sentiment, mock_prosody_stressed), indent=2))

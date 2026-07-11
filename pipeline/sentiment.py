"""
Scores the SENTIMENT of what was actually said, using FinBERT -- a BERT
model fine-tuned specifically on financial text (regular sentiment
models misread finance language: "our costs grew" sounds neutral/positive
in everyday English but is often bad news in an earnings context).

NOTE: like transcribe.py, this downloads a model on first use from
huggingface.co -- needs normal internet access.
"""
import os
import torch
from transformers import pipeline

_sentiment_pipeline = None


def _pick_device_index():
    """
    transformers' pipeline() defaults to CPU (device=-1) unless told
    otherwise. On the AMD Developer Cloud instance with ROCm PyTorch
    installed, torch.cuda.is_available() is True and device=0 routes
    this onto the AMD GPU the same way it would for an NVIDIA GPU.
    Set SENTIMENT_DEVICE=cpu to force CPU.
    """
    if os.environ.get("SENTIMENT_DEVICE") == "cpu":
        return -1
    return 0 if torch.cuda.is_available() else -1


def get_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            top_k=None,  # replaces deprecated return_all_scores=True
            device=_pick_device_index(),
        )
    return _sentiment_pipeline


def score_text_sentiment(text):
    """
    Returns e.g. {"label": "negative", "positive": 0.05, "negative": 0.81, "neutral": 0.14}
    """
    if not text or not text.strip():
        return {"label": "neutral", "positive": 0.0, "negative": 0.0, "neutral": 1.0}

    clf = get_pipeline()
    raw = clf(text[:512])  # FinBERT has a token limit; truncate long segments

    # Newer transformers versions return a flat list of {label, score} dicts
    # for a single string input; older versions nested it one level deeper.
    # Handle both so this doesn't break across environments/versions.
    scores = raw[0] if isinstance(raw[0], list) else raw

    score_dict = {s["label"].lower(): round(s["score"], 4) for s in scores}
    top_label = max(score_dict, key=score_dict.get)

    return {"label": top_label, **score_dict}


def score_transcript_sentiment(transcript_segments):
    """Adds sentiment scoring to each transcript segment."""
    results = []
    for seg in transcript_segments:
        sentiment = score_text_sentiment(seg["text"])
        results.append({**seg, "sentiment": sentiment})
    return results


if __name__ == "__main__":
    import sys
    import json

    test_texts = [
        "We are pleased to report strong revenue growth this quarter, exceeding expectations.",
        "Unfortunately we have to report a significant decline and we are withdrawing our guidance.",
    ]

    for t in test_texts:
        print(f"\nText: {t}")
        print(json.dumps(score_text_sentiment(t), indent=2))

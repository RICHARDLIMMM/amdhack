"""
Takes the fused signal + supporting evidence (transcript text, prosody
numbers) and asks Gemma (via Fireworks API) to write a short,
EVIDENCE-CITED explanation -- turning a bare "SELL_LEANING" label into
something that reads like an actual analyst note.

Same discipline as OLS_PROMPT: confidence-tagged, must cite a SPECIFIC
piece of evidence (a quote, a timestamp, a number) rather than inventing
a plausible-sounding justification. If there isn't enough evidence to
explain the signal, it should say so rather than making something up.

NOTE: needs a Fireworks API key (from your hackathon $50 credit) set as
an environment variable: FIREWORKS_API_KEY
"""
import os
import json
import time
from openai import OpenAI  # Fireworks exposes an OpenAI-compatible API

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/gemma2-9b-it"
MODEL_CANDIDATES = [
    os.environ.get("FIREWORKS_MODEL"),
    DEFAULT_MODEL,
    "accounts/fireworks/models/llama-v3p1-8b-instruct",
]


def get_client():
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set FIREWORKS_API_KEY as an environment variable first "
            "(get it from your AMD AI Developer Program Fireworks credits)."
        )
    return OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)


def _models_to_try():
    seen = set()
    models = []
    for model in MODEL_CANDIDATES:
        if model and model not in seen:
            seen.add(model)
            models.append(model)
    return models


def fallback_reasoning(fused_segment, confidence=None):
    """Deterministic explanation used when the LLM is unavailable."""
    text = fused_segment.get("text", "").strip()
    signal = fused_segment.get("signal", "HOLD_NEUTRAL")
    confidence = confidence or fused_segment.get("confidence", "CANNOT_DETERMINE")
    evidence = []
    if text:
        evidence.append(text[:180])

    pitch = fused_segment.get("pitch_mean_hz")
    energy = fused_segment.get("energy_mean")
    prosody_bits = []
    if pitch is not None:
        prosody_bits.append(f"pitch_mean={pitch} Hz")
    if energy is not None:
        prosody_bits.append(f"energy_mean={energy}")
    if prosody_bits:
        evidence.append(", ".join(prosody_bits))

    return {
        "explanation": (
            f"{signal} was produced from the segment text"
            + (" and available prosody features" if prosody_bits else "")
            + ". The LLM reasoning service was unavailable, so this explanation is generated locally from the pipeline evidence."
        ),
        "evidence_cited": evidence,
        "confidence": confidence,
    }


REASONING_PROMPT = """You are a financial analyst assistant. You are given:
1. A transcript segment from an earnings call
2. Prosody data (pitch/energy) for that segment
3. A fused signal (SELL_LEANING / BUY_LEANING / HOLD_NEUTRAL) with a confidence tag

Write a SHORT (2-3 sentence) explanation of why this signal was produced,
citing SPECIFIC evidence from the transcript text or prosody numbers given.

RULES (do not violate these):
- Only cite evidence that is actually present in the input below. Do not invent quotes, numbers, or events not shown.
- If prosody data is missing/null, do not describe tone or delivery -- discuss text content only.
- If you cannot find clear supporting evidence for the signal, say so explicitly rather than guessing a plausible-sounding reason.
- Do not soften or escalate the confidence tag that was given to you -- report it as-is.

INPUT:
Transcript text: "{text}"
Timestamp: {start}s - {end}s
Prosody: pitch_mean={pitch_mean} Hz, pitch_std={pitch_std} Hz, energy_mean={energy_mean}
Fused signal: {signal}
Confidence: {confidence}
Discordant tone flag: {discordant_flag}

Respond with ONLY valid JSON in this exact format, nothing else:
{{"explanation": "...", "evidence_cited": ["...", "..."], "confidence": "{confidence}"}}
"""


def generate_reasoning(fused_segment):
    """
    fused_segment: one dict from fusion.py's output, e.g.
    {"start":..., "end":..., "text":..., "signal":..., "confidence":..., ...}
    plus prosody fields if you merge them in before calling this.
    """
    client = get_client()

    prompt = REASONING_PROMPT.format(
        text=fused_segment.get("text", ""),
        start=fused_segment.get("start"),
        end=fused_segment.get("end"),
        pitch_mean=fused_segment.get("pitch_mean_hz", "null"),
        pitch_std=fused_segment.get("pitch_std_hz", "null"),
        energy_mean=fused_segment.get("energy_mean", "null"),
        signal=fused_segment.get("signal"),
        confidence=fused_segment.get("confidence"),
        discordant_flag=fused_segment.get("discordant_tone_flag"),
    )

    # Retry transient errors, then try fallback model ids. Fireworks model
    # slugs can change or be unavailable for an account; don't let that poison
    # every segment's JSON with provider error text.
    last_error = None
    for model in _models_to_try():
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,  # low temperature -- we want consistent, literal reporting, not creative writing
                    max_tokens=300,
                )
                last_error = None
                break
            except Exception as e:
                last_error = e
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))  # 2s, then 4s
        if last_error is None:
            break
    else:
        return fallback_reasoning(fused_segment)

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
        return fallback_reasoning(fused_segment, confidence="PARSE_ERROR")


if __name__ == "__main__":
    # Example fused segment to test against once FIREWORKS_API_KEY is set
    example = {
        "start": 842.3,
        "end": 851.7,
        "text": "Unfortunately we have to report a significant decline this quarter, and we are withdrawing our full-year guidance amid ongoing restructuring.",
        "pitch_mean_hz": 125.2,
        "pitch_std_hz": 31.0,
        "energy_mean": 0.10,
        "signal": "SELL_LEANING",
        "confidence": "CONFIRMED",
        "discordant_tone_flag": False,
    }
    result = generate_reasoning(example)
    print(json.dumps(result, indent=2))

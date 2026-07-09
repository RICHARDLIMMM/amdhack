"""
Measures HOW something was said, not what was said:
- Pitch (fundamental frequency): rising/unstable pitch can indicate stress
- Energy (loudness/intensity): flat, low energy can indicate hesitation;
  sudden spikes can indicate emphasis or agitation

This is intentionally simple and descriptive -- we report the numbers,
we do NOT claim "this means the CEO is nervous." That interpretation
(if any) belongs in the reasoning layer later, clearly labeled as
low-confidence, not asserted here as fact.
"""
import librosa
import numpy as np


def extract_prosody_for_segment(audio_path, start_sec, end_sec, sr=16000):
    """
    Loads just the portion of audio between start_sec and end_sec and
    computes pitch + energy statistics for that window.
    """
    y, _ = librosa.load(audio_path, sr=sr, offset=start_sec, duration=max(end_sec - start_sec, 0.1))

    if len(y) == 0:
        return _empty_result()

    # Energy: root-mean-square amplitude over short frames
    rms = librosa.feature.rms(y=y)[0]
    energy_mean = float(np.mean(rms))
    energy_std = float(np.std(rms))

    # Pitch: using pyin (probabilistic YIN) -- more robust to noise than
    # basic autocorrelation, good default for speech
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
        voiced_f0 = voiced_f0[~np.isnan(voiced_f0)]
    except Exception:
        voiced_f0 = np.array([])

    if len(voiced_f0) > 0:
        pitch_mean = float(np.mean(voiced_f0))
        pitch_std = float(np.std(voiced_f0))
    else:
        pitch_mean = None
        pitch_std = None

    return {
        "start": round(start_sec, 2),
        "end": round(end_sec, 2),
        "energy_mean": round(energy_mean, 4),
        "energy_std": round(energy_std, 4),
        "pitch_mean_hz": round(pitch_mean, 1) if pitch_mean is not None else None,
        "pitch_std_hz": round(pitch_std, 1) if pitch_std is not None else None,
        "confidence": "CONFIRMED" if pitch_mean is not None else "CANNOT_DETERMINE",
    }


def _empty_result():
    return {
        "energy_mean": None, "energy_std": None,
        "pitch_mean_hz": None, "pitch_std_hz": None,
        "confidence": "CANNOT_DETERMINE",
    }


def extract_prosody_for_transcript(audio_path, transcript_segments):
    """
    Takes the Whisper transcript segments (each with start/end times) and
    computes prosody for each one -- this is what lines up "what was said"
    with "how it sounded" at the same moment.
    """
    results = []
    for seg in transcript_segments:
        prosody = extract_prosody_for_segment(audio_path, seg["start"], seg["end"])
        results.append({**seg, **prosody})
    return results


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python prosody.py <path_to_audio.wav> [start_sec] [end_sec]")
        sys.exit(1)

    audio_path = sys.argv[1]
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    end = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0

    result = extract_prosody_for_segment(audio_path, start, end)
    print(json.dumps(result, indent=2))

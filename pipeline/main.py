"""
End-to-end: video/audio file -> final structured JSON with signals +
evidence-cited explanations.

Usage:
    python main.py path/to/earnings_call.mp4

Requires FIREWORKS_API_KEY set as an environment variable for the
reasoning step (see reasoning.py). Transcription and sentiment steps
need normal internet access on first run (model downloads).
"""
import sys
import json
import os

from dotenv import load_dotenv
load_dotenv()  # see backend/api.py for why this call is required

from audio_extractor import extract_audio
from transcribe import transcribe_with_timestamps
from prosody import extract_prosody_for_transcript
from sentiment import score_transcript_sentiment
from fusion import fuse_segment
from reasoning import generate_reasoning


def run_pipeline(input_path, output_json="pipeline_results.json", whisper_size="base", add_reasoning=True):
    print(f"[1/5] Extracting audio from {input_path} ...")
    audio_path = extract_audio(input_path)

    print(f"[2/5] Transcribing with Whisper ({whisper_size}) ...")
    transcript_segments = transcribe_with_timestamps(audio_path, model_size=whisper_size)
    print(f"      Got {len(transcript_segments)} transcript segments.")

    print("[3/5] Extracting prosody per segment ...")
    prosody_segments = extract_prosody_for_transcript(audio_path, transcript_segments)

    print("[4/5] Scoring sentiment per segment (FinBERT) ...")
    sentiment_segments = score_transcript_sentiment(transcript_segments)

    print("[5/5] Fusing signals" + (" + generating reasoning" if add_reasoning else "") + " ...")
    results = []
    for sent_seg, pros_seg in zip(sentiment_segments, prosody_segments):
        fusion = fuse_segment(sent_seg["sentiment"], pros_seg)
        record = {
            "start": sent_seg["start"],
            "end": sent_seg["end"],
            "text": sent_seg["text"],
            "pitch_mean_hz": pros_seg.get("pitch_mean_hz"),
            "pitch_std_hz": pros_seg.get("pitch_std_hz"),
            "energy_mean": pros_seg.get("energy_mean"),
            **fusion,
        }

        if add_reasoning and os.environ.get("FIREWORKS_API_KEY"):
            try:
                record["reasoning"] = generate_reasoning(record)
            except Exception as e:
                record["reasoning"] = {"error": str(e)}

        results.append(record)

    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} segments saved to {output_json}")
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_video_or_audio> [whisper_size]")
        print("  whisper_size: tiny/base/small/medium/large-v3 (default: base)")
        sys.exit(1)

    input_path = sys.argv[1]
    whisper_size = sys.argv[2] if len(sys.argv) > 2 else "base"
    run_pipeline(input_path, whisper_size=whisper_size)

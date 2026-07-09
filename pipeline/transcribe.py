"""
Transcribes audio into text WITH timestamps for each segment/sentence.
Timestamps matter because later we need to line up "what was said" with
"how it sounded" (prosody) at the SAME moment in time.

NOTE: first run downloads the Whisper model (a few hundred MB, one-time,
cached after that). This needs normal internet access -- won't work in
a fully locked-down sandbox, but works fine on a normal machine or the
AMD Developer Cloud VM.
"""
import whisper


_model = None

def get_model(size="base"):
    """
    Model size options (bigger = more accurate, slower):
    tiny < base < small < medium < large-v3

    Start with "base" for fast iteration while building/testing.
    Switch to "large-v3" once things work end-to-end and you have
    GPU time (e.g. on AMD Developer Cloud) -- this is one of the
    concrete "better than Wajih's version" upgrades we talked about,
    since bigger models are usually too slow without a real GPU.
    """
    global _model
    if _model is None:
        # device="cpu" forced explicitly -- avoids crashing on older/incompatible
        # local GPUs (e.g. Quadro P620). The real GPU-accelerated run happens
        # on the AMD Developer Cloud VM instead, not on a local dev machine.
        _model = whisper.load_model(size, device="cpu")
    return _model


def transcribe_with_timestamps(audio_path, model_size="base"):
    """
    Returns a list of segments:
    [{"start": 0.0, "end": 4.2, "text": "Good afternoon everyone..."}, ...]
    """
    model = get_model(model_size)
    result = model.transcribe(audio_path, verbose=False)

    segments = [
        {
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip(),
        }
        for seg in result["segments"]
    ]
    return segments


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <path_to_audio.wav>")
        sys.exit(1)

    segments = transcribe_with_timestamps(sys.argv[1])
    print(json.dumps(segments, indent=2))

    with open("transcript.json", "w") as f:
        json.dump(segments, f, indent=2)
    print(f"\nSaved {len(segments)} segments to transcript.json")

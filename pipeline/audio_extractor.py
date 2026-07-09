"""
Pulls the audio track out of a video file and saves it as a clean 16kHz
mono WAV -- the format Whisper and most audio models expect.

Why 16kHz mono: video audio is often stereo at 44.1/48kHz, which is more
data than these models need and can actually slow them down or need
extra resampling internally. Converting once up front keeps every
downstream step consistent and fast.
"""
import subprocess
import os


def extract_audio(video_path, output_wav_path=None, sample_rate=16000):
    """
    Extracts audio from a video file into a mono WAV file.
    Returns the path to the extracted audio.
    """
    if output_wav_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_wav_path = f"{base}_audio.wav"

    cmd = [
        "ffmpeg", "-y",           # -y: overwrite output if it exists
        "-i", video_path,
        "-vn",                    # no video
        "-ac", "1",                # mono
        "-ar", str(sample_rate),   # sample rate
        "-acodec", "pcm_s16le",    # standard uncompressed WAV encoding
        output_wav_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")

    return output_wav_path


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python audio_extractor.py <path_to_video_or_audio>")
        sys.exit(1)

    out = extract_audio(sys.argv[1])
    print(f"Extracted audio to: {out}")

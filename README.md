# AlphaStream Omni — Full Project Structure

```
AMD_HACKATHON/
├── environment.yml         # conda setup (or use requirements.txt for plain pip/venv)
├── requirements.txt
├── .gitignore              # keeps videos/models/secrets out of git
│
├── pipeline/               # video/audio -> structured signal JSON
│   ├── audio_extractor.py
│   ├── transcribe.py       # Whisper
│   ├── prosody.py          # pitch/energy
│   ├── sentiment.py        # FinBERT
│   ├── fusion.py           # combines into BUY/SELL/HOLD signal
│   ├── reasoning.py        # Gemma evidence-cited explanation
│   └── main.py             # run this: python main.py video.mp4
│
├── backend/                # API layer serving the frontend
│   ├── insights.py         # sentiment trend / key figures / flagged moments
│   ├── rag_index.py        # cross-call search (chatbot)
│   ├── reasoning_chat.py   # Gemma chatbot answers
│   └── api.py              # run this: uvicorn api:app --reload
│
├── data/
│   ├── raw_videos/         # downloaded mp4s (gitignored -- too large to commit)
│   └── calls/              # tagged, processed call JSONs (DO commit these)
│
├── scripts/
│   └── tag_call.py         # wraps pipeline output with call_id/company/date metadata
│
└── tests/                  # add test scripts here as you go
```

## Setup

**Conda:**
```bash
conda env create -f environment.yml
conda activate alphastream-omni
```

**Or plain venv:**
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Also needs `ffmpeg` installed at the system level if not using conda
(conda's `environment.yml` already includes it):
```bash
sudo apt install ffmpeg     # Linux
brew install ffmpeg         # Mac
```

Set your Fireworks key (put it in a `.env` file, already gitignored):
```
FIREWORKS_API_KEY=your_key_here
```

## Full workflow, start to finish

**1. Download a call**
```bash
yt-dlp -f "best[height<=720]" -o "data/raw_videos/palantir_q1_2026.mp4" \
    "https://www.youtube.com/watch?v=1Aghjshi3U8"
```

**2. Test on a SHORT clip first (debug phase — CPU, small model, fast iteration)**
Trim a 2-3 min test clip, or just try the full file with `whisper_size="tiny"`
to sanity-check the pipeline runs without errors before committing to a
long GPU run.

**3. Run the full pipeline (real run — ideally on AMD Cloud GPU, large-v3 model)**
```bash
cd pipeline
python main.py ../data/raw_videos/palantir_q1_2026.mp4 large-v3
```
Produces `pipeline_results.json`.

**4. Tag it with metadata and move it into data/calls/**
```bash
cd ../scripts
python tag_call.py ../pipeline/pipeline_results.json PLTR_Q1_2026 "Palantir Technologies" 2026-05-05
```

**5. Start the backend, confirm the new call shows up**
```bash
cd ../backend
uvicorn api:app --reload --port 8000
curl http://localhost:8000/calls
```

**6. Point Dodoo's frontend at `http://localhost:8000` (or wherever you deploy it)**

## Notes

- `data/calls/*.json` files ARE meant to be committed to the repo — they're
  small, and they're your actual processed deliverable data (unlike the
  raw videos, which are gitignored).
- On the AMD Developer Cloud GPU, install the ROCm build of PyTorch per
  their setup docs BEFORE installing the rest of `requirements.txt` — the
  default torch package is CPU/CUDA, not ROCm.

# AlphaStream Omni — Deploy on AMD GPU + API guide for your teammate

## 1. Deploy on the AMD Developer Cloud instance (fast path)

You're on a GPU droplet-style instance (Digital Ocean/Vultr under the hood), so
this is just SSH + normal Linux. From your `labtest` terminal:

```bash
# 1. Get the code onto the instance (push this folder to a repo, or scp it up)
git clone <your-repo-url> alphastream-omni
cd alphastream-omni

# 2. Install the ROCm build of PyTorch FIRST -- the plain `pip install torch`
#    in requirements.txt is CUDA/CPU only and will silently run on CPU.
#    Get the exact command from AMD's ROCm PyTorch install docs for your
#    ROCm version (check `rocm-smi` / `cat /opt/rocm/.info/version` first),
#    it looks like:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# 3. Verify the GPU is actually visible to torch BEFORE running anything else
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Should print: True  <Instinct GPU name>
# If it prints False, stop here and fix the torch/ROCm install -- everything
# downstream will silently fall back to CPU otherwise (that was bug #1).

# 4. Now install everything else
pip install -r requirements.txt

# 5. Set your keys
export FIREWORKS_API_KEY=your_key_here

# 6. Sanity check ffmpeg is present (needed for audio extraction)
ffmpeg -version

# 7. Start the API
cd backend
uvicorn api:app --host 0.0.0.0 --port 8000
```

**Exposing port 8000 to your friend / the internet** — options, fastest first:
- If the instance has a public IP with an open firewall for 8000, just share
  `http://<instance-ip>:8000` directly.
- If the lab environment only exposes things through the `labtest` proxy path
  (like Jupyter-style environments do), check whether it forwards arbitrary
  ports via a URL pattern (often something like `.../proxy/8000/`) — look at
  the AMD hackathon's "Technology & Access" page/Discord for the exact
  pattern for your instance type.
- If neither works cleanly under time pressure: run `ngrok http 8000` (or
  `cloudflared tunnel --url http://localhost:8000`) on the instance and share
  that URL. This is the most reliable option when you're not sure how the
  platform's networking is configured and the clock is running.

**Before your demo/judging window:** confirm `FIREWORKS_API_KEY` is set and that
whichever Gemma model you're pointing at in `reasoning.py` / `reasoning_chat.py`
is actually live. `reasoning.py` currently points at a **custom paid Fireworks
deployment** (`accounts/.../deployments/hfb7e8n8`, ~$7/hr) that has to be
manually started — if that deployment isn't running when your friend hits
`/chatbot` or uploads a video, those calls will fail. Given today's deadline,
consider switching `MODEL` in both files to a stock serverless Fireworks model
(like the one in `TEST.py`: `accounts/fireworks/models/gemma-4-26b-a4b-it`)
so there's nothing you can forget to spin up or accidentally leave running.

---

## 2. API contract for your friend (FastAPI backend, port 8000)

Base URL: `http://<wherever-you-deployed>:8000`

### `GET /calls`
List of processed calls (powers a dropdown).
```json
[{"call_id": "PLTR_Q1_2026", "company": "Palantir Technologies", "call_date": "2026-05-05"}]
```

### `GET /calls/{call_id}`
Full data for one call's analysis page.
```json
{
  "company": "Palantir Technologies",
  "call_date": "2026-05-05",
  "summary": "...",
  "key_figures": {"revenue": "...", "operating_margin": "...", "guidance_status": "withdrawn"},
  "sentiment_trend": [{"timestamp_sec": 10.0, "label": "0:10", "score": 0.42}],
  "flagged_moments": [{"timestamp_sec": 842.3, "label": "14:02", "reason": "..."}],
  "risk_score": 8.4,
  "sentiment_delta": -1.1,
  "signal_strength": 0.82,
  "pipeline_log": [{"step": "Extracting audio stream...", "status": "complete"}],
  "context_metadata": {"sentiment_datapoints": 40, "flagged_moments_count": 2, "call_duration": "30:00"},
  "system_config": {"model": "Whisper large-v3", "prosody": "librosa", "sentiment": "FinBERT", "fusion": "..."},
  "segments": [ /* full per-segment array: start, end, text, sentiment, signal, confidence, reasoning */ ]
}
```

### `POST /calls/upload`  (multipart/form-data)
Uploads a video, runs the FULL pipeline synchronously, returns the same shape
as `GET /calls/{call_id}` when done.

Fields:
| field | required | notes |
|---|---|---|
| `file` | yes | the video file |
| `company` | yes | e.g. "Palantir Technologies" |
| `call_date` | no | `YYYY-MM-DD`, defaults to today |
| `call_id` | no | auto-generated from company+date if omitted |
| `whisper_size` | no | `tiny`/`base`/`small`/`medium`/`large-v3`, default `base` |

Example your friend can run directly:
```bash
curl -X POST http://<host>:8000/calls/upload \
  -F "file=@earnings_call.mp4" \
  -F "company=Palantir Technologies" \
  -F "call_date=2026-05-05" \
  -F "whisper_size=large-v3"
```
```python
import requests
resp = requests.post(
    "http://<host>:8000/calls/upload",
    files={"file": open("earnings_call.mp4", "rb")},
    data={"company": "Palantir Technologies", "call_date": "2026-05-05", "whisper_size": "large-v3"},
)
print(resp.json())
```
Note: this call BLOCKS until the whole pipeline finishes (audio extract →
Whisper → prosody → FinBERT → fusion → Gemma reasoning). On GPU with
`large-v3` this should be much faster than CPU, but a 30-60 min call could
still take a couple minutes — tell your friend to set a generous client
timeout rather than assume it's instant.

### `POST /chatbot`
Ask a question across all loaded calls; returns a cited answer.
```bash
curl -X POST http://<host>:8000/chatbot \
  -H "Content-Type: application/json" \
  -d '{"question": "why was guidance withdrawn?"}'
```
```json
{
  "answer": "...",
  "evidence_cited": ["...", "..."],
  "sources": [{"call_id": "PLTR_Q2_2026", "timestamp": "14:02"}],
  "confidence": "CONFIRMED"
}
```

All endpoints already have `CORS allow_origins=["*"]` set in `api.py`, so your
friend's frontend (any origin) can call these directly with `fetch`/`axios`
with no extra setup on their end.

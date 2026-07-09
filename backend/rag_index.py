"""
Lets the chatbot search across segments from MULTIPLE earnings calls at
once, to answer cross-call questions like "is this quarter worse than
last quarter?"

Uses TF-IDF (keyword-based matching) rather than neural embeddings --
this runs fully offline with no model download, which matters for
testing in a locked-down environment, and is genuinely good enough for
a hackathon-scale index (a handful of calls, a few hundred segments).

UPGRADE PATH: once you have normal internet access, you can swap this
for real semantic embeddings (e.g. via Fireworks' embedding endpoint,
or sentence-transformers) for better matching on questions that don't
share exact keywords with the transcript -- but TF-IDF is a solid,
zero-dependency starting point that already works for most real
questions ("guidance", "revenue", "risky" etc. tend to appear in the
relevant segments themselves).
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MultiCallIndex:
    def __init__(self):
        self.chunks = []       # list of {"call": ..., "timestamp": ..., "text": ..., "signal": ..., ...}
        self.vectorizer = None
        self.matrix = None

    def add_call(self, call_id, company, segments):
        """
        call_id: short identifier, e.g. "PLTR_Q1_2026"
        segments: the raw pipeline output list for that call
        """
        for seg in segments:
            self.chunks.append({
                "call_id": call_id,
                "company": company,
                "timestamp_sec": seg["start"],
                "label": self._format_ts(seg["start"]),
                "text": seg["text"],
                "signal": seg.get("signal"),
                "confidence": seg.get("confidence"),
            })

    def build(self):
        """Call this once after all calls have been added, before searching."""
        if not self.chunks:
            raise RuntimeError("No calls added yet -- call add_call() first.")
        texts = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, question, top_k=5):
        """
        Returns the top_k most relevant chunks across ALL loaded calls,
        each with which call/timestamp it came from -- this is what lets
        the chatbot cite "Q2 2026 call, 14:02" instead of just a quote
        with no source.
        """
        if self.vectorizer is None:
            raise RuntimeError("Call build() before searching.")

        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix)[0]

        ranked_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                continue  # no meaningful match, don't force-include noise
            chunk = self.chunks[idx]
            results.append({**chunk, "relevance_score": round(float(scores[idx]), 3)})
        return results

    @staticmethod
    def _format_ts(start_sec):
        minutes = int(start_sec // 60)
        seconds = int(start_sec % 60)
        return f"{minutes}:{seconds:02d}"


if __name__ == "__main__":
    import json

    index = MultiCallIndex()

    index.add_call("PLTR_Q1_2026", "Palantir Technologies", [
        {"start": 10, "text": "Good afternoon, welcome to our Q1 2026 earnings call."},
        {"start": 124.5, "text": "Revenue of $2.1 billion, up 39% year over year, ahead of guidance.", "signal": "BUY_LEANING", "confidence": "CONFIRMED"},
        {"start": 300, "text": "We are raising our full year guidance given strong momentum.", "signal": "BUY_LEANING", "confidence": "CONFIRMED"},
    ])

    index.add_call("PLTR_Q2_2026", "Palantir Technologies", [
        {"start": 15, "text": "Welcome to our Q2 2026 earnings call."},
        {"start": 842.3, "text": "We are withdrawing our full-year guidance amid ongoing restructuring.", "signal": "SELL_LEANING", "confidence": "CONFIRMED"},
        {"start": 1297, "text": "Restructuring costs weighed on margins this quarter.", "signal": "SELL_LEANING", "confidence": "CONFIRMED"},
    ])

    index.build()

    print("Query: 'why was guidance withdrawn'")
    print(json.dumps(index.search("why was guidance withdrawn"), indent=2))

    print("\nQuery: 'revenue growth'")
    print(json.dumps(index.search("revenue growth"), indent=2))

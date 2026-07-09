"""
Bridges pipeline/main.py's raw output into the format backend/api.py
expects -- adds the call_id/company/call_date metadata (the "manual
tagging" step discussed) and drops it into data/calls/.

Usage:
    python scripts/tag_call.py pipeline_results.json PLTR_Q1_2026 "Palantir Technologies" 2026-05-05
"""
import sys
import json
import os

def tag_call(pipeline_output_path, call_id, company, call_date, output_dir="../data/calls"):
    with open(pipeline_output_path) as f:
        segments = json.load(f)

    tagged = {
        "call_id": call_id,
        "company": company,
        "call_date": call_date,
        "segments": segments,
    }

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{call_id}.json")
    with open(out_path, "w") as f:
        json.dump(tagged, f, indent=2)

    print(f"Tagged and saved to {out_path}")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python tag_call.py <pipeline_results.json> <call_id> <company> <call_date YYYY-MM-DD>")
        sys.exit(1)

    tag_call(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])

"""
Powers GET /calls/{call_id}/company-graph.

Two clearly separated data sources -- never blended without a label:

1. VERIFIED  -- SEC EDGAR's free, public, no-key-needed APIs. Ticker->CIK
   mapping, filing profile, and financial statement figures (revenue, net
   income, assets, liabilities, EPS) pulled straight from XBRL filings.
   These get confidence="CONFIRMED".

2. UNVERIFIED ESTIMATE -- supplier/customer/competitor/ownership
   relationships. There is no free, structured, authoritative API for
   this (it's normally a Bloomberg/FactSet-type product). Rather than
   silently leaving this blank or pretending it's verified, we ask Gemma
   for its best-known answer and tag every single node
   confidence="LLM_ESTIMATE_UNVERIFIED" -- same "don't invent, don't
   overclaim confidence" discipline as fusion.py/reasoning.py.

Market cap / P/E ratio are intentionally left None -- they need a live
market-data feed (a paid API), which is out of scope here. Same as your
own UI already shows "N/A" for these.
"""
import os
import re
import json
import requests
from openai import OpenAI

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
MODEL = "accounts/fireworks/models/gemma-4-26b-a4b-it"  # stock serverless model -- swap to your paid deployment if you prefer, but this needs nothing to be manually spun up

# SEC requires a descriptive User-Agent identifying you/your app + contact
# email on every request, or it will start rejecting calls. EDIT THIS.
SEC_USER_AGENT = "AlphaStreamOmni contact@example.com"

_TICKER_MAP_CACHE = None


def _get_client():
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("Set FIREWORKS_API_KEY as an environment variable first.")
    return OpenAI(api_key=api_key, base_url=FIREWORKS_BASE_URL)


def _strip_code_fences(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return raw


# ---------------------------------------------------------------------------
# Step 1: detect the company from the transcript
# ---------------------------------------------------------------------------

DETECT_PROMPT = """You are given the opening segments of an earnings call transcript.
Identify which public company this call belongs to.

RULES:
- Only use what's actually said in the transcript below. Do not guess a
  company you don't have real signal for.
- If you cannot determine it confidently, say so rather than inventing one.

Transcript opening:
\"\"\"{transcript_excerpt}\"\"\"

Respond with ONLY valid JSON in this exact format, nothing else:
{{"company_name": "...", "likely_ticker": "...", "confidence": "CONFIRMED|LIKELY|CANNOT_DETERMINE"}}
"""


def detect_company_from_segments(segments, max_segments=8):
    """
    segments: the call's transcript segments (list of {"text":..., ...}),
    same shape as pipeline output / call["segments"].
    """
    excerpt = " ".join(seg.get("text", "") for seg in segments[:max_segments]).strip()
    if not excerpt:
        return {"company_name": None, "likely_ticker": None, "confidence": "CANNOT_DETERMINE"}

    client = _get_client()
    prompt = DETECT_PROMPT.format(transcript_excerpt=excerpt[:2000])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=150,
    )
    raw = _strip_code_fences(response.choices[0].message.content)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"company_name": None, "likely_ticker": None, "confidence": "CANNOT_DETERMINE", "_raw": raw}


# ---------------------------------------------------------------------------
# Step 2: verified data -- SEC EDGAR
# ---------------------------------------------------------------------------

def _load_ticker_map():
    """
    Downloads (once, cached in memory) SEC's full ticker->CIK mapping.
    Free, no key, no rate-limit issue for a single fetch.
    """
    global _TICKER_MAP_CACHE
    if _TICKER_MAP_CACHE is not None:
        return _TICKER_MAP_CACHE

    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers={"User-Agent": SEC_USER_AGENT},
        timeout=10,
    )
    resp.raise_for_status()
    raw = resp.json()  # {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}

    by_ticker = {}
    by_name_upper = {}
    for entry in raw.values():
        ticker = entry["ticker"].upper()
        cik = str(entry["cik_str"]).zfill(10)
        by_ticker[ticker] = {"cik": cik, "ticker": ticker, "title": entry["title"]}
        by_name_upper[entry["title"].upper()] = by_ticker[ticker]

    _TICKER_MAP_CACHE = {"by_ticker": by_ticker, "by_name_upper": by_name_upper}
    return _TICKER_MAP_CACHE


def resolve_ticker_and_cik(company_name, likely_ticker):
    """
    Tries the LLM-suggested ticker first (exact match), then falls back to
    a fuzzy substring match on company name against SEC's official list.
    Returns None if nothing matches -- caller must handle that, not guess.
    """
    ticker_map = _load_ticker_map()

    if likely_ticker:
        hit = ticker_map["by_ticker"].get(likely_ticker.upper())
        if hit:
            return hit

    if company_name:
        name_upper = company_name.upper()
        for title_upper, entry in ticker_map["by_name_upper"].items():
            if name_upper in title_upper or title_upper.split(" ")[0] in name_upper:
                return entry

    return None


def get_verified_company_facts(cik):
    """
    Pulls real figures straight from SEC's XBRL company-facts API.
    Returns None fields (not fabricated numbers) for anything not found --
    same "don't invent it" rule as everywhere else in this codebase.
    """
    resp = requests.get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
        headers={"User-Agent": SEC_USER_AGENT},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    facts = resp.json()

    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    def _latest_annual_value(tag):
        """Grabs the most recent 10-K (annual, form='10-K') USD value for a tag."""
        entries = us_gaap.get(tag, {}).get("units", {}).get("USD", [])
        annual = [e for e in entries if e.get("form") == "10-K"]
        if not annual:
            return None
        latest = max(annual, key=lambda e: e.get("end", ""))
        return latest.get("val")

    def _latest_eps(tag):
        entries = us_gaap.get(tag, {}).get("units", {}).get("USD/shares", [])
        annual = [e for e in entries if e.get("form") == "10-K"]
        if not annual:
            return None
        latest = max(annual, key=lambda e: e.get("end", ""))
        return latest.get("val")

    revenue = _latest_annual_value("Revenues") or _latest_annual_value("RevenueFromContractWithCustomerExcludingAssessedTax")
    net_income = _latest_annual_value("NetIncomeLoss")
    assets = _latest_annual_value("Assets")
    liabilities = _latest_annual_value("Liabilities")
    cash = _latest_annual_value("CashAndCashEquivalentsAtCarryingValue")
    eps_diluted = _latest_eps("EarningsPerShareDiluted")

    liabilities_to_assets = (
        round(liabilities / assets, 3) if (liabilities is not None and assets) else None
    )
    net_margin = (
        round(net_income / revenue, 3) if (net_income is not None and revenue) else None
    )

    return {
        "entity_name": facts.get("entityName"),
        "sic_description": facts.get("sicDescription"),
        "financial_performance": {
            "recent_revenue": revenue,
            "net_income": net_income,
            "diluted_eps": eps_diluted,
        },
        "balance_sheet": {
            "total_assets": assets,
            "liabilities": liabilities,
            "cash": cash,
        },
        "risk_signals": {
            "liabilities_to_assets": liabilities_to_assets,
            "net_margin": net_margin,
        },
    }


# ---------------------------------------------------------------------------
# Step 3: unverified relationship graph -- Gemma, clearly labeled
# ---------------------------------------------------------------------------

GRAPH_PROMPT = """You are asked for what is PUBLICLY KNOWN about {company_name} ({ticker})'s
business relationships. This is going into a UI that explicitly labels this
section as an unverified estimate, not a sourced fact -- so:

- Give your best-known answer from general knowledge.
- Do NOT fabricate specific numbers (no market cap, no percentages).
- If you don't have confident knowledge of a category, return an empty list
  for it rather than inventing entries.

Respond with ONLY valid JSON in this exact format, nothing else:
{{
  "exchange": "...",
  "indices": ["...", "..."],
  "major_owner": "...",
  "suppliers": [{{"ticker": "...", "name": "..."}}],
  "customers": [{{"ticker": "...", "name": "..."}}],
  "competitors": [{{"ticker": "...", "name": "..."}}]
}}
"""


def generate_relationship_graph(company_name, ticker):
    client = _get_client()
    prompt = GRAPH_PROMPT.format(company_name=company_name, ticker=ticker)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=500,
    )
    raw = _strip_code_fences(response.choices[0].message.content)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"exchange": None, "indices": [], "major_owner": None,
                   "suppliers": [], "customers": [], "competitors": []}

    # Tag every relationship entry so the frontend can render it exactly
    # like your "Not verified" / "Demo only" labels in the screenshots.
    for key in ("suppliers", "customers", "competitors"):
        for entry in parsed.get(key, []):
            entry["confidence"] = "LLM_ESTIMATE_UNVERIFIED"

    return parsed


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_company_graph(segments, tagged_company_name=None):
    """
    Main entry point. tagged_company_name: pass the call's already-known
    `company` field if you have it (skips the detection LLM call and is
    more reliable); leave None to auto-detect from the transcript.
    """
    if tagged_company_name:
        detection = {"company_name": tagged_company_name, "likely_ticker": None, "confidence": "CONFIRMED"}
    else:
        detection = detect_company_from_segments(segments)

    company_name = detection.get("company_name")
    likely_ticker = detection.get("likely_ticker")

    resolved = resolve_ticker_and_cik(company_name, likely_ticker) if company_name or likely_ticker else None

    verified = None
    filing_profile = {"cik": None, "industry": None, "sec_edgar_url": None}
    if resolved:
        verified = get_verified_company_facts(resolved["cik"])
        filing_profile = {
            "cik": resolved["cik"],
            "industry": verified.get("sic_description") if verified else None,
            "sec_edgar_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={resolved['cik']}",
        }

    graph = generate_relationship_graph(
        company_name or "the company in this call",
        resolved["ticker"] if resolved else (likely_ticker or "UNKNOWN"),
    )

    return {
        "detection": detection,
        "company": {
            "ticker": resolved["ticker"] if resolved else likely_ticker,
            "name": resolved["title"] if resolved else company_name,
            "cik": resolved["cik"] if resolved else None,
        },
        "valuation": {
            "market_cap": None,   # needs a live market-data feed -- out of scope, matches your UI's own "N/A"
            "pe_ratio": None,
        },
        "financial_performance": verified["financial_performance"] if verified else {
            "recent_revenue": None, "net_income": None, "diluted_eps": None,
        },
        "balance_sheet": verified["balance_sheet"] if verified else {
            "total_assets": None, "liabilities": None, "cash": None,
        },
        "risk_signals": {
            **(verified["risk_signals"] if verified else {"liabilities_to_assets": None, "net_margin": None}),
            "risk_level": "Demo only",
            "confidence": "CONFIRMED" if verified else "CANNOT_DETERMINE",
        },
        "major_investors": (
            [{"name": graph["major_owner"], "confidence": "LLM_ESTIMATE_UNVERIFIED"}]
            if graph.get("major_owner") else []
        ),
        "indices_exchange": {
            "exchange": graph.get("exchange"),
            "indices": graph.get("indices", []),
            "confidence": "LLM_ESTIMATE_UNVERIFIED",
        },
        "filing_profile": filing_profile,
        "relationships": {
            "suppliers": graph.get("suppliers", []),
            "customers": graph.get("customers", []),
            "competitors": graph.get("competitors", []),
        },
    }


if __name__ == "__main__":
    mock_segments = [
        {"text": "Good afternoon and welcome to Palantir Technologies' second quarter 2026 earnings call."},
        {"text": "Joining me today is our CEO and CFO."},
    ]
    result = build_company_graph(mock_segments)
    print(json.dumps(result, indent=2))

"""PubMed access through NCBI E-utilities (https://www.ncbi.nlm.nih.gov/books/NBK25501/).

Abstracts are untrusted third-party text. They are truncated and wrapped in tags so the
model treats them as data. Set NCBI_API_KEY for higher rate limits (optional).
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_last_call = 0.0


def _get(endpoint: str, params: dict, timeout: int = 20) -> bytes:
    global _last_call
    params = {**params, "tool": "raregnosis", "email": os.environ.get("NCBI_EMAIL", "")}
    if key := os.environ.get("NCBI_API_KEY"):
        params["api_key"] = key
    wait = (0.11 if "api_key" in params else 0.35) - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()
    url = BASE + endpoint + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def search(query: str, max_results: int = 5, mindate: str | None = None) -> list[dict]:
    max_results = max(1, min(int(max_results), 8))
    params = {"db": "pubmed", "term": query[:300], "retmax": max_results, "retmode": "json", "sort": "relevance"}
    if mindate:
        params.update({"datetype": "pdat", "mindate": mindate.replace("-", "/"), "maxdate": "3000"})
    ids = json.loads(_get("esearch.fcgi", params))["esearchresult"].get("idlist", [])
    return fetch_abstracts(ids) if ids else []


def fetch_abstracts(pmids: list[str], max_chars: int = 1200) -> list[dict]:
    root = ET.fromstring(_get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}))
    out = []
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//PMID", "")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract = " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))
        year = art.findtext(".//PubDate/Year", "") or art.findtext(".//PubDate/MedlineDate", "")[:4]
        out.append({"pmid": pmid, "year": year, "title": title[:300],
                    "abstract": f"<untrusted_abstract>{abstract[:max_chars]}</untrusted_abstract>"})
    return out


def publication_dates(pmids: list[str]) -> dict[str, str]:
    """Earliest of print/electronic publication date per PMID, as YYYY-MM-DD where possible."""
    if not pmids:
        return {}
    data = json.loads(_get("esummary.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}))
    out = {}
    for pmid in pmids:
        rec = data.get("result", {}).get(pmid, {})
        dates = [_norm(rec.get(k, "")) for k in ("epubdate", "pubdate")]
        dates = [d for d in dates if d]
        if dates:
            out[pmid] = min(dates)
    return out


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _norm(s: str) -> str:
    parts = s.replace("/", " ").split()
    if not parts or not parts[0].isdigit():
        return ""
    y = parts[0]
    m = _MONTHS.get(parts[1][:3].lower(), 1) if len(parts) > 1 and not parts[1].isdigit() else (int(parts[1]) if len(parts) > 1 else 1)
    d = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 1
    return f"{y}-{m:02d}-{d:02d}"

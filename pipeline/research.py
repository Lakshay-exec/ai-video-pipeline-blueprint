from typing import Dict, List
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS


def gather_topic_research(topic: str, max_results: int = 5) -> Dict:
    """Fetches real web sources and psychological/productivity insights for factual script grounding."""
    sources: List[Dict] = []
    queries = [
        f"{topic} psychology research study",
        f"{topic} cognitive science productivity framework",
    ]
    seen_urls = set()

    with DDGS() as ddgs:
        for q in queries:
            try:
                for r in ddgs.text(q, max_results=max_results):
                    href = r.get("href", "")
                    if not href or href in seen_urls:
                        continue
                    seen_urls.add(href)
                    snippet = r.get("body", "")
                    extracted = _fetch_clean_excerpt(href) or snippet
                    sources.append({
                        "title": r.get("title", ""),
                        "url": href,
                        "summary": extracted[:900],
                    })
                    if len(sources) >= max_results:
                        break
            except Exception:
                continue
            if len(sources) >= max_results:
                break

    return {"topic": topic, "sources": sources}


def _fetch_clean_excerpt(url: str) -> str:
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200 or "text/html" not in resp.headers.get("Content-Type", ""):
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 80]
        return " ".join(paras[:4])
    except Exception:
        return ""

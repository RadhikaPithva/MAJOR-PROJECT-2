from typing import Optional, Dict, Any
import requests
import feedparser


class ArxivAgent:
    API_URL = "http://export.arxiv.org/api/query"

    def __init__(self):
        print("[ArxivAgent] initialized")

    def search(self, query: str) -> Optional[Dict[str, Any]]:
        print(f"[ArxivAgent] search called with query='{query[:60]}...'")
        try:
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": 1,
            }
            r = requests.get(self.API_URL, params=params, timeout=10,
                             headers={"User-Agent": "hallucination-guard/1.0"})
            r.raise_for_status()
            feed = feedparser.parse(r.text)
            if not feed.entries:
                print("[ArxivAgent] no entries found")
                return None
            e = feed.entries[0]
            title = e.get("title", "")
            summary = e.get("summary", "")
            link = e.get("link", "")
            authors = ", ".join(a.get("name", "") for a in e.get("authors", [])[:4])
            text = f"Title: {title}\nAuthors: {authors}\nAbstract: {summary}"
            print(f"[ArxivAgent] found entry: {title}")
            return {
                "source": f"arXiv: {title}",
                "text": text.strip()[:4000],
                "url": link,
            }
        except Exception as e:
            print("[ArxivAgent] ERROR:", e)
            return None

from typing import Optional, Dict, Any
import requests


class CrossRefAgent:
    API_URL = "https://api.crossref.org/works"

    def __init__(self):
        print("[CrossRefAgent] initialized")

    def search(self, query: str) -> Optional[Dict[str, Any]]:
        print(f"[CrossRefAgent] search called with query='{query[:60]}...'")
        try:
            params = {"query": query, "rows": 1}
            r = requests.get(self.API_URL, params=params, timeout=10,
                             headers={"User-Agent": "hallucination-guard/1.0"})
            r.raise_for_status()
            data = r.json()
            items = data.get("message", {}).get("items", [])
            if not items:
                print("[CrossRefAgent] no items found")
                return None
            it = items[0]
            title = " ".join(it.get("title", []))
            authors = ", ".join(
                f"{a.get('given','')} {a.get('family','')}"
                for a in it.get("author", [])[:4]
            )
            year = None
            if "published-print" in it and "date-parts" in it["published-print"]:
                year = it["published-print"]["date-parts"][0][0]
            elif "created" in it and "date-parts" in it["created"]:
                year = it["created"]["date-parts"][0][0]
            doi = it.get("DOI", "")
            text = (
                f"Title: {title}\n"
                f"Authors: {authors}\n"
                f"Year: {year}\n"
                f"DOI: {doi}\n"
                f"Publisher: {it.get('publisher','')}"
            )
            print(f"[CrossRefAgent] found work: {title}")
            return {
                "source": f"CrossRef: {title}",
                "text": text.strip()[:3000],
                "url": f"https://doi.org/{doi}" if doi else "",
            }
        except Exception as e:
            print("[CrossRefAgent] ERROR:", e)
            return None

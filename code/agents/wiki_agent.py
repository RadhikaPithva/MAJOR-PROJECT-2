from typing import Optional, Dict, Any
import requests


class WikipediaAgent:
    API_URL = "https://en.wikipedia.org/w/api.php"

    def __init__(self):
        print("[WikipediaAgent] initialized")

    def search(self, query: str) -> Optional[Dict[str, Any]]:
        print(f"[WikipediaAgent] search called with query='{query[:60]}...'")
        try:
            params = {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "utf8": 1,
                "format": "json",
                "srlimit": 1,
            }
            r = requests.get(self.API_URL, params=params, timeout=8,
                             headers={"User-Agent": "hallucination-guard/1.0"})
            r.raise_for_status()
            data = r.json()
            search = data.get("query", {}).get("search", [])
            if not search:
                print("[WikipediaAgent] no search results")
                return None
            title = search[0]["title"]

            params = {
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "titles": title,
                "format": "json",
                "utf8": 1,
            }
            r = requests.get(self.API_URL, params=params, timeout=8,
                             headers={"User-Agent": "hallucination-guard/1.0"})
            r.raise_for_status()
            data = r.json()
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                print("[WikipediaAgent] no pages for title")
                return None
            page = next(iter(pages.values()))
            extract = page.get("extract", "")
            if not extract:
                print("[WikipediaAgent] empty extract")
                return None

            print(f"[WikipediaAgent] got page: {title}")
            return {
                "source": f"Wikipedia: {title}",
                "text": extract.strip()[:3000],
                "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            }
        except Exception as e:
            print(f"[WikipediaAgent] ERROR:", e)
            return None

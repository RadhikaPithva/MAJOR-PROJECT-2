from typing import Optional, Dict, Any
import requests


class DuckDuckGoAgent:
    API_URL = "https://api.duckduckgo.com/"

    def __init__(self):
        print("[DuckDuckGoAgent] initialized")

    def search(self, query: str) -> Optional[Dict[str, Any]]:
        print(f"[DuckDuckGoAgent] search called with query='{query[:60]}...'")
        try:
            params = {
                "q": query,
                "format": "json",
                "no_html": 1,
                "no_redirect": 1,
            }
            r = requests.get(self.API_URL, params=params, timeout=8)
            r.raise_for_status()
            data = r.json()
            text = data.get("AbstractText") or ""
            if not text and data.get("RelatedTopics"):
                first = data["RelatedTopics"][0]
                if isinstance(first, dict):
                    text = first.get("Text", "")
            if not text:
                print("[DuckDuckGoAgent] no abstract text found")
                return None
            print("[DuckDuckGoAgent] got instant answer")
            return {
                "source": "DuckDuckGo Instant Answer",
                "text": text.strip()[:2000],
                "url": data.get("AbstractURL") or "",
            }
        except Exception as e:
            print("[DuckDuckGoAgent] ERROR:", e)
            return None

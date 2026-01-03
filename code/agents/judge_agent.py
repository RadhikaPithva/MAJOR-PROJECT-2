from typing import List, Dict, Any, Optional

from utils.text_utils import split_into_sentences, split_into_claims, deduplicate
from utils.research_utils import is_research_claim

from agents.wiki_agent import WikipediaAgent
from agents.ddg_agent import DuckDuckGoAgent
from agents.crossref_agent import CrossRefAgent
from agents.arxiv_agent import ArxivAgent
from agents.nli_agent import NliAgent


class JudgeAgent:
    """
    Hybrid evidence judge with multi-claim verification.
    """

    def __init__(
        self,
        wiki_agent: WikipediaAgent,
        ddg_agent: DuckDuckGoAgent,
        crossref_agent: CrossRefAgent,
        arxiv_agent: ArxivAgent,
        nli_agent: NliAgent,
    ):
        print("[JudgeAgent] initialized")
        self.wiki = wiki_agent
        self.ddg = ddg_agent
        self.crossref = crossref_agent
        self.arxiv = arxiv_agent
        self.nli = nli_agent

    def _get_evidence_research(self, claim: str) -> Optional[Dict[str, Any]]:
        print("[JudgeAgent] _get_evidence_research called")

        if self.crossref:
            ev = self.crossref.search(claim)
            if ev:
                return ev

        if self.arxiv:
            ev = self.arxiv.search(claim)
            if ev:
                return ev

        if self.wiki:
            ev = self.wiki.search(claim)
            if ev:
                return ev

        if self.ddg:
            ev = self.ddg.search(claim)
            if ev:
                return ev

        return None

    def _get_evidence_general(self, claim: str) -> Optional[Dict[str, Any]]:
        print("[JudgeAgent] _get_evidence_general called")

        if self.wiki:
            ev = self.wiki.search(claim)
            if ev:
                return ev

        if self.ddg:
            ev = self.ddg.search(claim)
            if ev:
                return ev

        if self.crossref:
            ev = self.crossref.search(claim)
            if ev:
                return ev

        if self.arxiv:
            ev = self.arxiv.search(claim)
            if ev:
                return ev

        return None

    def evaluate_answer(self, answer: str) -> List[Dict[str, Any]]:
        print("[JudgeAgent] evaluate_answer called")


        # 🔥 HARD GUARD
        if answer.startswith("[GENERATION_FAILED]"):
            print("[JudgeAgent] Skipping evaluation due to generation failure.")
            return []

        sentences = deduplicate(split_into_sentences(answer))
        results: List[Dict[str, Any]] = []

        for sent in sentences:
            claims = deduplicate(split_into_claims(sent))

            for claim in claims:
                if not claim.strip():
                    continue

                research_flag = is_research_claim(claim)

                if research_flag:
                    evidence = self._get_evidence_research(claim)
                else:
                    evidence = self._get_evidence_general(claim)

                if evidence is None:
                    nli_result = {
                        "label": "NEUTRAL",
                        "scores": {
                            "ENTAILMENT": 0.2,
                            "NEUTRAL": 0.6,
                            "CONTRADICTION": 0.2,
                        },
                    }
                    ev_text = "No reliable external evidence found."
                    ev_source = "None"
                    ev_url = ""
                else:
                    ev_text = evidence["text"]
                    ev_source = evidence.get("source", "external")
                    ev_url = evidence.get("url", "")
                    nli_result = self.nli.check(claim, ev_text)

                results.append(
                    {
                        "sentence": sent,
                        "claim": claim,
                        "research_like": research_flag,
                        "evidence_text": ev_text,
                        "evidence_source": ev_source,
                        "evidence_url": ev_url,
                        "nli_label": nli_result["label"],
                        "nli_scores": nli_result["scores"],
                    }
                )

        print(f"[JudgeAgent] evaluate_answer -> {len(results)} claims evaluated.")
        return results

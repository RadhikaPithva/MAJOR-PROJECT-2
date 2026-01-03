from groq import Groq
from utils.research_utils import is_research_claim
import os
from dotenv import load_dotenv

load_dotenv()   # 🔥 THIS IS IMPORTANT

class GeneratorAgent:
    def __init__(self):
        print("[GeneratorAgent] Initializing Groq API client")

        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        print("[GeneratorAgent] Groq client ready")

    def generate(self, user_query: str) -> str:
        print(f"[GeneratorAgent] Generating answer: {user_query[:60]}...")

        research_q = is_research_claim(user_query)

        if research_q:
            system_prompt = (
                "You are an academic research assistant. "
                "Answer with paper title, authors, and year. "
                "If unsure, say you do not know."
            )
        else:
            system_prompt = (
                "You are a factual assistant. "
                "Answer clearly and completely. "
                "Do not hallucinate facts."
            )

        response = self.client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
            temperature=0.2,
            max_tokens=300,
        )

        answer = response.choices[0].message.content.strip()

        if len(answer.split()) < 5:
            return "[GENERATION_FAILED] The model failed to generate a complete factual answer."

        print("[GeneratorAgent] Generation complete.")
        return answer

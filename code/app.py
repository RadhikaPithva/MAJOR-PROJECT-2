import streamlit as st

from agents.generator_agent import GeneratorAgent
from agents.nli_agent import NliAgent
from agents.wiki_agent import WikipediaAgent
from agents.ddg_agent import DuckDuckGoAgent
from agents.crossref_agent import CrossRefAgent
from agents.arxiv_agent import ArxivAgent
from agents.judge_agent import JudgeAgent

from utils.metrics_utils import compute_scores
from utils.explanation_utils import generate_explanation
from utils.correction_utils import suggest_correction
from utils.final_answer_utils import build_corrected_answer


# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Hybrid Real-Time Hallucination Guard",
    layout="wide",
)

st.title("🛡️ Hybrid Multi-Agent Real-Time Hallucination Detection")
st.info(
    "This system verifies LLM-generated answers using authoritative external sources "
    "(Wikipedia, CrossRef, arXiv) and detects hallucinations at claim level."
)

# =========================
# Sidebar settings
# =========================
st.sidebar.header("Settings")

mode = st.sidebar.selectbox(
    "Task mode",
    ["Question Answering", "Summarization"]
)

show_hallucinations = st.sidebar.checkbox(
    "Show Hallucinated Parts", True
)

show_corrections = st.sidebar.checkbox(
    "Show Suggested Corrections", True
)

st.sidebar.markdown("---")


# =========================
# Load agents (cached)
# =========================
@st.cache_resource
def get_gen_agent():
    return GeneratorAgent()

@st.cache_resource
def get_nli_agent():
    return NliAgent(model_name="facebook/bart-large-mnli")

@st.cache_resource
def get_wiki_agent():
    return WikipediaAgent()

@st.cache_resource
def get_ddg_agent():
    return DuckDuckGoAgent()

@st.cache_resource
def get_crossref_agent():
    return CrossRefAgent()

@st.cache_resource
def get_arxiv_agent():
    return ArxivAgent()

@st.cache_resource
def get_judge_agent():
    return JudgeAgent(
        wiki_agent=get_wiki_agent(),
        ddg_agent=get_ddg_agent(),
        crossref_agent=get_crossref_agent(),
        arxiv_agent=get_arxiv_agent(),
        nli_agent=get_nli_agent(),
    )


print("[app] loading agents...")
gen_agent = get_gen_agent()
judge_agent = get_judge_agent()
print("[app] agents ready")


# =========================
# Input UI
# =========================
if mode == "Question Answering":
    user_text = st.text_input("Enter your question:")
else:
    user_text = st.text_area("Enter text / topic to summarize:")

run_btn = st.button("Run Hallucination Detection")


# =========================
# Main pipeline
# =========================
if run_btn and user_text.strip():
    with st.spinner("Running LLM → Evidence APIs → NLI verification..."):
        print("[app] pipeline start")

        llm_input = (
            user_text
            if mode == "Question Answering"
            else f"Summarize the following text:\n\n{user_text}"
        )

        answer = gen_agent.generate(llm_input)

        if answer.startswith("[GENERATION_FAILED]"):
            st.error("❌ LLM could not generate a reliable answer.")
            st.metric("Faithfulness Score", 0.0)
            st.metric("Hallucination Score", 1.0)
            st.stop()

        evaluated = judge_agent.evaluate_answer(answer)
        faithfulness, hallucination = compute_scores(evaluated)

        print("[app] evaluation done")

    # =========================
    # Verdict badge
    # =========================
    if faithfulness > 0.7:
        st.success("🟢 Verdict: Reliable Answer")
    elif faithfulness > 0.4:
        st.warning("🟡 Verdict: Partially Reliable Answer")
    else:
        st.error("🔴 Verdict: Hallucinated Answer")

    # =========================
    # Metrics
    # =========================
    st.markdown("## 📊 Answer Quality Metrics")

    colA, colB = st.columns(2)
    with colA:
        st.metric("Faithfulness Score", round(faithfulness, 2))
    with colB:
        st.metric("Hallucination Score", round(hallucination, 2))

    # =========================
    # Confidence meter
    # =========================
    st.markdown("### 📈 Confidence Level")
    confidence = int(faithfulness * 100)
    st.progress(confidence)
    st.write(f"Confidence: **{confidence}%**")

    # =========================
    # Simple explanation
    # =========================
    st.markdown("### 🧠 Simple Explanation")
    for line in generate_explanation(faithfulness, hallucination):
        st.write(line)

    # =========================
    # Final corrected answer
    # =========================
    corrected_answer = build_corrected_answer(evaluated)

    st.markdown("## ✅ Final Evidence-Grounded Answer")
    st.success(corrected_answer)

    # =========================
    # Layout: two columns
    # =========================
    col1, col2 = st.columns([2, 2])

    # -------- LEFT: Highlighted answer
    with col1:
        st.subheader("🔍 LLM Answer with Hallucination Highlighting")

        html_parts = []
        for item in evaluated:
            text = item.get("claim", item["sentence"])
            label = item["nli_label"].upper()
            scores = item["nli_scores"]

            if "ENTAIL" in label:
                color = "#d4f8d4"
                prefix = "✅ Supported"
            elif "CONTRAD" in label:
                if not show_hallucinations:
                    continue
                color = "#ffd6d6"
                prefix = "❌ Hallucinated"
            else:
                color = "#fff3cd"
                prefix = "⚠️ Uncertain"

            tooltip = (
                f"ENTAILMENT: {scores.get('ENTAILMENT',0):.2f} | "
                f"NEUTRAL: {scores.get('NEUTRAL',0):.2f} | "
                f"CONTRADICTION: {scores.get('CONTRADICTION',0):.2f}"
            )

            html_parts.append(
                f"<span style='background-color:{color}; padding:4px; "
                f"border-radius:4px' title='{tooltip}'>"
                f"{prefix}: {text}</span>"
            )

        st.markdown("<br><br>".join(html_parts), unsafe_allow_html=True)

        st.markdown("### 🧾 Raw LLM Answer")
        st.write(answer)

    # -------- RIGHT: Evidence & corrections
    with col2:
        st.subheader("📚 Evidence & NLI Details")

        for i, item in enumerate(evaluated, start=1):
            label = item["nli_label"].upper()
            header = f"Claim {i}: {label}"

            with st.expander(header):
                st.write("**Claim:**", item.get("claim", item["sentence"]))
                st.write("**Evidence Source:**", item["evidence_source"])
                if item["evidence_url"]:
                    st.write(f"[Open source]({item['evidence_url']})")
                st.write("**Evidence Snippet:**")
                st.write(item["evidence_text"])
                st.write("**NLI Scores:**", item["nli_scores"])

                if "CONTRAD" in label and show_corrections:
                    st.markdown("### 🔧 Suggested Correction")
                    st.write(
                        suggest_correction(
                            item.get("claim", item["sentence"]),
                            item["evidence_text"],
                        )
                    )

else:
    st.info("Enter a question or text, then click **Run Hallucination Detection**.")

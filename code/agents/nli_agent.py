from transformers import pipeline

class NliAgent:
    """
    Crash-proof NLI Agent.
    Works with any MNLI model output shape.
    """

    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        print(f"[NliAgent] Loading NLI model: {model_name}")
        self.pipe = pipeline(
            "text-classification",
            model=model_name,
            return_all_scores=True
        )
        print("[NliAgent] Model loaded successfully.")

    def check(self, claim: str, evidence: str):
        print(f"[NliAgent] Checking claim: '{claim[:40]}...' against evidence.")

        try:
            raw_output = self.pipe({"text": evidence, "text_pair": claim})
        except Exception as e:
            print("[NliAgent] NLI ERROR → fallback NEUTRAL:", e)
            return {
                "label": "NEUTRAL",
                "scores": {
                    "ENTAILMENT": 0.33,
                    "NEUTRAL": 0.34,
                    "CONTRADICTION": 0.33
                }
            }

        print("[NliAgent] RAW OUTPUT:", raw_output)

        # Normalize to list-of-dicts format
        if isinstance(raw_output, list) and len(raw_output) > 0 and isinstance(raw_output[0], list):
            result = raw_output[0]
        elif isinstance(raw_output, list) and len(raw_output) > 0 and isinstance(raw_output[0], dict):
            result = raw_output
        elif isinstance(raw_output, dict):
            result = [raw_output]
        else:
            print("[NliAgent] Unexpected format → fallback NEUTRAL")
            return {
                "label": "NEUTRAL",
                "scores": {
                    "ENTAILMENT": 0.20,
                    "NEUTRAL": 0.60,
                    "CONTRADICTION": 0.20
                }
            }

        # Extract scores
        scores = {}

        for entry in result:
            if not isinstance(entry, dict):
                continue

            label = entry.get("label", "").upper().replace("LABEL_", "")

            # Normalize labels from any MNLI model
            if label in ["ENTAILMENT", "LABEL_0"]:
                label = "ENTAILMENT"
            elif label in ["NEUTRAL", "LABEL_1"]:
                label = "NEUTRAL"
            elif label in ["CONTRADICTION", "LABEL_2"]:
                label = "CONTRADICTION"

            score = entry.get("score", 0.0)
            scores[label] = score

        if not scores:
            print("[NliAgent] No scores found → fallback.")
            scores = {"ENTAILMENT": 0.33, "NEUTRAL": 0.34, "CONTRADICTION": 0.33}

        final_label = max(scores, key=scores.get)

        print(f"[NliAgent] Final Decision → {final_label}", scores)

        return {
            "label": final_label,
            "scores": scores
        }

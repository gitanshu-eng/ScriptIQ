import numpy as np

DIGIT_LABELS = [str(i) for i in range(10)]
ALPHABET_LABELS = [chr(ord("A") + i) for i in range(26)]


class ScriptIQPredictor:
    def __init__(
        self,
        digit_model=None,
        alphabet_model=None,
        confidence_threshold: float = 0.75,
        margin_threshold: float = 0.25,
    ):
        self.digit_model = digit_model
        self.alphabet_model = alphabet_model
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

    def _run_model(self, model, labels, tensor_28x28x1, domain: str):
        batch = np.expand_dims(tensor_28x28x1, axis=0)
        probs = model.predict(batch, verbose=0)[0].astype(np.float64)
        probs = probs / (np.sum(probs) + 1e-12)

        top_indices = np.argsort(probs)[::-1]
        best_idx = int(top_indices[0])
        second_idx = int(top_indices[1])

        top1_prob = float(probs[best_idx])
        top2_prob = float(probs[second_idx])
        margin = top1_prob - top2_prob

        entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
        norm_entropy = entropy / np.log(len(labels))

        top_3 = [
            {"label": labels[int(i)], "confidence": round(float(probs[int(i)]) * 100.0, 2)}
            for i in top_indices[:3]
        ]

        is_uncertain = False
        reasons = []
        if top1_prob < self.confidence_threshold:
            is_uncertain = True
            reasons.append(f"low confidence ({round(top1_prob * 100, 1)}%)")
        if margin < self.margin_threshold:
            is_uncertain = True
            reasons.append(f"close runner-up '{labels[second_idx]}' ({round(top2_prob * 100, 1)}%)")
        if norm_entropy > 0.35:
            is_uncertain = True
            reasons.append(f"high entropy ({round(norm_entropy, 3)})")

        return {
            "prediction": labels[best_idx],
            "confidence": round(top1_prob * 100.0, 2),
            "domain": domain,
            "class_index": best_idx,
            "normalized_entropy": round(norm_entropy, 4),
            "is_uncertain": is_uncertain,
            "uncertainty_reason": (
                "Ambiguous stroke detected: " + ", ".join(reasons)
                if is_uncertain
                else "Clear stroke separation with high model certainty."
            ),
            "top_3": top_3,
            "_score": top1_prob * (1.0 - norm_entropy),
        }

    def predict(self, tensor_28x28x1: np.ndarray, mode: str = "auto") -> dict:
        mode = (mode or "auto").lower()

        if mode == "digit":
            res = self._run_model(self.digit_model, DIGIT_LABELS, tensor_28x28x1, "digit")
            res["alternate_domain_best"] = None
            res.pop("_score", None)
            return res

        if mode == "alphabet":
            res = self._run_model(self.alphabet_model, ALPHABET_LABELS, tensor_28x28x1, "alphabet")
            res["alternate_domain_best"] = None
            res.pop("_score", None)
            return res

        d_res = self._run_model(self.digit_model, DIGIT_LABELS, tensor_28x28x1, "digit")
        a_res = self._run_model(self.alphabet_model, ALPHABET_LABELS, tensor_28x28x1, "alphabet")

        if d_res["_score"] >= a_res["_score"]:
            winner, runner = d_res, a_res
        else:
            winner, runner = a_res, d_res

        winner["alternate_domain_best"] = {
            "label": runner["prediction"],
            "confidence": runner["confidence"],
            "domain": runner["domain"],
        }
        winner.pop("_score", None)
        return winner

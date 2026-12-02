"""Choose the next question by information gain over the plausible diseases, and decide when to stop."""
import json

import numpy as np

from ai.config import CFG, ROOT
from ai.conformal import case_result

IG = CFG["infogain"]
_EXPORT = json.loads((ROOT / "artifacts" / "likelihoods.json").read_text(encoding="utf-8"))
SYMPTOMS = _EXPORT["symptoms"]
LIKELIHOODS = np.array(_EXPORT["p"])  # (symptoms, classes): P(symptom present | disease) on training patients


def _entropy(joint: np.ndarray) -> np.ndarray:
    """-sum a log2 a over the last axis, taking 0 log 0 as 0."""
    return -(joint * np.log2(np.where(joint > 0, joint, 1))).sum(axis=-1)


def information_gain(prior: np.ndarray, lik: np.ndarray) -> np.ndarray:
    """Expected drop in disease entropy (bits) from asking each symptom; lik is (symptoms, diseases)."""
    yes = lik * prior
    no = prior - yes
    # H(disease | answer) = H(disease, answer) - H(answer)
    answer = np.stack([yes.sum(axis=1), no.sum(axis=1)], axis=1)
    return _entropy(prior) - (_entropy(yes) + _entropy(no) - _entropy(answer))


def best_question(p, diseases, x, lik: np.ndarray = LIKELIHOODS):
    """Unanswered symptom with the largest expected gain among the candidate diseases (the conformal set plus the
    most probable ones); returns (symptom index, gain in bits)."""
    candidates = np.union1d(diseases, np.argsort(-p, kind="stable")[:IG["top_k"]]).astype(int)
    gain = information_gain(p[candidates] / p[candidates].sum(), lik[:, candidates])
    gain[x != 0] = -1  # already answered
    best = int(gain.argmax())
    return best, float(gain[best])


def next_step(p, x, conf: dict, asked: int, level: str, alpha: float = CFG["conformal"]["alpha"],
              lik: np.ndarray = LIKELIHOODS) -> dict:
    """After `asked` follow-up questions: status "ask" (symptom index and gain), "stop" (reason) or
    "need_main_complaint". p are class probabilities, x the three-state symptom vector, level the triage level."""
    if level == "EMERGENCY":
        return {"status": "stop", "reason": "emergency"}
    case = case_result(p, x, conf, alpha)
    if case["status"] == "need_main_complaint":
        return case
    if len(case["diseases"]) == 1 and asked >= IG["min_questions"]:
        return {"status": "stop", "reason": "single_disease"}
    if asked >= IG["max_questions"]:
        return {"status": "stop", "reason": "max_questions"}
    best, gain = best_question(p, case["diseases"], x, lik)
    if gain <= IG["min_gain_bits"]:
        return {"status": "stop", "reason": "no_informative_question"}
    return {"status": "ask", "symptom": best, "gain": gain}


def consult_view(x, skipped=(), lik: np.ndarray = LIKELIHOODS):
    """What the model is shown when "no" answers stay out of its input (they are unknown to it), and the
    likelihoods with every answered or skipped question switched off so it is not asked again."""
    lik = lik.copy()
    lik[np.flatnonzero(x)] = 0
    lik[list(skipped)] = 0
    return np.where(x == 1, 1.0, 0.0), lik


def app_step(p, x, conf: dict, asked: int, level: str, alpha: float = CFG["conformal"]["alpha"],
             lik: np.ndarray = LIKELIHOODS, min_questions: int = IG["app_min_questions"]) -> dict:
    """next_step, except that a one-disease set keeps the questions going until `min_questions` were asked
    (unless the level is EMERGENCY) and stops only when no question is informative."""
    step = next_step(p, x, conf, asked, level, alpha, lik)
    if step.get("reason") != "single_disease" or asked >= min_questions:
        return step
    best, gain = best_question(p, case_result(p, x, conf, alpha)["diseases"], x, lik)
    if gain <= IG["min_gain_bits"]:
        return {"status": "stop", "reason": "no_informative_question"}
    return {"status": "ask", "symptom": best, "gain": gain}

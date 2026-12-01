"""Split conformal prediction with score 1 - p_true, pooled and per group of known-symptom count. numpy only."""
import numpy as np

NEED_PROMPT = "Kya takleef hai? / What is the main complaint?"


def quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score; 1.0 (every class stays in) when n is too small for alpha."""
    k = int(np.ceil(round((len(scores) + 1) * (1 - alpha), 9)))  # round: float noise must not add a rank
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else 1.0


def group_of(known: np.ndarray, edges: list) -> np.ndarray:
    """Group index per row from its count of known symptoms (present + said no); -1 when nothing is known."""
    return np.searchsorted(edges, known, side="right") - 1


def calibrate(p, y, known, patient, alphas, edges, min_patients) -> dict:
    """Thresholds per alpha, pooled and per group; a group with too few distinct patients gets the pooled one."""
    score = 1 - p[np.arange(len(y)), y]
    g = group_of(known, edges)
    pooled = [quantile(score, a) for a in alphas]
    patients = [len(np.unique(patient[g == i])) for i in range(len(edges))]
    group_q = [[quantile(score[g == i], a) for a in alphas] if n >= min_patients else pooled
               for i, n in enumerate(patients)]
    return {"alphas": list(alphas), "group_edges": list(edges), "pooled_q": pooled, "group_q": group_q,
            "group_patients": patients, "min_group_patients": min_patients}


def predict_sets(p, known, conf: dict, alpha: float, mondrian: bool = True) -> np.ndarray:
    """Boolean (rows, classes): classes with 1 - p within the threshold. An empty row means refer;
    a row with no known symptom is always empty."""
    i, g = conf["alphas"].index(alpha), group_of(known, conf["group_edges"])
    q = np.array(conf["group_q"])[g, i] if mondrian else np.full(len(g), conf["pooled_q"][i])
    return (1 - p <= q[:, None]) & (g >= 0)[:, None]


def case_result(p, x, conf: dict, alpha: float, factors=None) -> dict:
    """Decision for one case: "need_main_complaint" when no symptom is present (only "no" answers or nothing),
    "refer" when the set is empty, else "set" with class indices, most probable first. "low_evidence" warns
    that too few symptoms are present to trust the coverage. With prior shift factors (one per class) the set is
    the union of the shifted and unshifted sets, so a shift never drops a disease, and is ordered by shifted p."""
    present = int((x == 1).sum())
    if not present:
        return {"status": "need_main_complaint", "prompt": NEED_PROMPT, "diseases": []}
    known = np.array([np.count_nonzero(x)])
    keep = predict_sets(p[None], known, conf, alpha)[0]
    if factors is not None:
        p = p * factors / (p * factors).sum()
        keep |= predict_sets(p[None], known, conf, alpha)[0]
    diseases = [int(i) for i in np.argsort(-p, kind="stable") if keep[i]]
    return {"status": "set" if diseases else "refer", "diseases": diseases,
            "low_evidence": present < conf["min_present"]}

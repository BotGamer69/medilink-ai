"""Screening for silent chronic conditions: blood pressure and sugar categories, trends over visits and a
questionnaire risk score. Thresholds are in kb/chronic.yaml. Never a diagnosis."""
import json
import math

import numpy as np
import yaml

from ai.config import CFG, ROOT

CHRONIC = yaml.safe_load((ROOT / "kb" / "chronic.yaml").read_text(encoding="utf-8"))
MESSAGES, BP, GLUCOSE = CHRONIC["messages"], CHRONIC["blood_pressure"], CHRONIC["glucose"]
RISK_FILE = ROOT / "artifacts" / "diabetes_risk.json"


def _result(row: dict) -> dict:
    screen = {True: MESSAGES["positive"], False: MESSAGES["negative"], None: None}[row.get("positive")]
    return {"category": row["category"], "screen": screen, "note": row.get("note"),
            "facts": [row["fact"]] if "fact" in row else []}


def blood_pressure(systolic: float, diastolic: float, scheme: str = CFG["chronic"]["bp_scheme"],
                   pregnant: bool | None = None) -> dict:
    """Adult scheme categories; when pregnancy is recorded, the pregnancy thresholds instead."""
    rows = BP["pregnancy"]["categories"] if pregnant else [BP["crisis"], *BP["schemes"][scheme]["categories"]]
    return _result(next(r for r in rows if systolic >= r["systolic"]
                        or (r["diastolic"] is not None and diastolic >= r["diastolic"])))


def glucose(value: float, test: str) -> dict:
    """test: fasting_glucose or random_glucose (mg/dL), or hba1c (percent)."""
    low = () if test == "hba1c" else GLUCOSE["low"]["rows"]
    row = next((r for r in low if value < r["below"]), None)
    return _result(row or next(r for r in GLUCOSE["tests"][test] if value >= r["min"]))


def trends(visits: list, n: int = CFG["chronic"]["trend_visits"]) -> list:
    """Measures that rose at every step over their last n recorded values; visits are oldest first."""
    series = {m: [v[m] for v in visits if v.get(m) is not None][-n:] for m in CHRONIC["trend_measures"]}
    return [f"rising_{m}" for m, x in series.items() if len(x) == n and (np.diff(x) > 0).all()]


def screen(visits: list, age: float | None = None, pregnant: bool | None = None,
           scheme: str = CFG["chronic"]["bp_scheme"]) -> dict:
    """Categories for the latest visit, trends over all, and facts to add to the triage facts. Facts are
    raised for every patient; the categories carry a warning for children and in pregnancy."""
    now = {k: v for k, v in visits[-1].items() if v is not None}
    results = {test: glucose(now[test], test) for test in GLUCOSE["tests"] if test in now}
    if "systolic_bp" in now and "diastolic_bp" in now:
        results["blood_pressure"] = blood_pressure(now["systolic_bp"], now["diastolic_bp"], scheme, pregnant)
    outside = pregnant or (age is not None and age < CHRONIC["adult_age"])
    return {"results": results, "facts": sorted({f for r in results.values() for f in r["facts"]}),
            "trends": trends(visits), "warnings": [MESSAGES["outside"]] if outside else []}


def age_band(age: float) -> int:
    """The survey's 13 age groups: 18-24, then five year steps, then 80 and older."""
    return min(max((int(age) - 15) // 5, 1), 13)


def risk_probability(model: dict, X: np.ndarray) -> np.ndarray:
    """Calibrated probability for rows of X in the model's feature order."""
    return 1 / (1 + np.exp(-(np.asarray(X, dtype=float) @ model["weights"] + model["intercept"])))


def diabetes_risk(answers: dict, age: float | None, pregnant: bool | None = None, model: dict | None = None) -> dict:
    """Questionnaire screen. answers: the model's features except Age (yes 1 / no 0, BMI, GenHlth 1 excellent
    to 5 poor, Sex 1 male). Adults only, not in pregnancy; unanswered questions are listed, never assumed."""
    model = model or json.loads(RISK_FILE.read_text(encoding="utf-8"))
    out = {"name": model["name"], "version": model["version"], "risk": None, "missing": []}
    if pregnant or (age is not None and age < CHRONIC["adult_age"]):
        return {**out, "screen": "not applicable: adults only, not for pregnancy"}
    values = {**answers, "Age": None if age is None else age_band(age)}
    missing = [f for f in model["features"] if values.get(f) is None or math.isnan(values[f])]
    if missing:
        return {**out, "screen": "not screened: answers missing", "missing": missing}
    p = float(risk_probability(model, [[values[f] for f in model["features"]]])[0])
    return {**out, "risk": p, "screen": MESSAGES["positive" if p >= model["threshold"] else "negative"]}

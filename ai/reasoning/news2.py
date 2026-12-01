"""NEWS2: score each vital sign against the bands in kb/news2.yaml and pick the clinical response."""
import math

import yaml

from ai.config import ROOT

NEWS2 = yaml.safe_load((ROOT / "kb" / "news2.yaml").read_text(encoding="utf-8"))
PARAMETERS = NEWS2["parameters"]


def _band(parameter: str, value: float) -> int:
    spec = PARAMETERS[parameter]
    f = 10 ** spec["decimals"]
    value = math.floor(value * f + 0.5 + 1e-9) / f  # half up; the epsilon absorbs float noise (38.05 * 10)
    return next(score for upper, score in spec["bands"] if upper is None or value <= upper)


def news2(vitals: dict, scale2: bool = False, age: float | None = None, pregnant: bool | None = None) -> dict:
    """Score `respiration_rate, spo2, on_oxygen, systolic_bp, pulse, consciousness, temperature`.
    scale2 is for patients with a prescribed 88-92% target. Missing readings are listed, never assumed
    normal, so an incomplete total is a lower bound. Under 16 or pregnant: risk "not_valid" and no total."""
    if pregnant or (age is not None and age < NEWS2["min_age"]):
        invalid = NEWS2["not_valid"]
        return {"total": None, "scores": {}, "missing": [], "complete": False, "risk": invalid["risk"],
                "response": invalid["response"], "facts": [invalid["fact"]]}
    v = {k: x for k, x in vitals.items() if x is not None}
    scores = {k: _band(k, v[k]) for k in ("respiration_rate", "systolic_bp", "pulse", "temperature") if k in v}
    if "spo2" in v and (not scale2 or "on_oxygen" in v):
        table = "spo2_scale1" if not scale2 else "spo2_scale2_oxygen" if v["on_oxygen"] else "spo2_scale2_air"
        scores["spo2"] = _band(table, v["spo2"])
    if "on_oxygen" in v:
        scores["on_oxygen"] = NEWS2["on_oxygen_score"] if v["on_oxygen"] else 0
    if "consciousness" in v:
        scores["consciousness"] = NEWS2["consciousness"][v["consciousness"]]
    names = ("respiration_rate", "spo2", "on_oxygen", "systolic_bp", "pulse", "consciousness", "temperature")
    missing = [k for k in names if k not in scores]
    total, worst = sum(scores.values()), max(scores.values(), default=0)
    row = next(r for r in NEWS2["responses"]
               if ("min_total" in r and total >= r["min_total"]) or ("red_score" in r and worst >= r["red_score"]))
    return {"total": total, "scores": scores, "missing": missing, "complete": not missing, "risk": row["risk"],
            "response": row["response"], "facts": [row["fact"]] if row["fact"] else []}

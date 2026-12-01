"""Outbreak alerts shift disease priors in their district: p'_k = p_k f_k / sum_j p_j f_j, with f_k = 2 while an
alert for disease k is active (14 days). Every shift is returned with its reason and expiry, never silently."""
from datetime import date, timedelta

import numpy as np

from ai.config import CFG

P = CFG["priors"]


def shift_prior(prior, classes: list, alerts: list, district: str, today: date) -> dict:
    """alerts: {"disease", "district", "raised" (date), "method"}. Returns the renormalised "prior", the per-class
    "factors" and one entry per shifted disease (its latest active alert) with "reason", "raised" and "expires".
    An alert is active from the day it is raised until `alert_days` later (the expiry day itself is not)."""
    life = timedelta(days=P["alert_days"])
    latest = {}
    for a in sorted(alerts, key=lambda a: a["raised"]):
        if a["district"] == district and a["raised"] <= today < a["raised"] + life:
            latest[a["disease"]] = a
    factors = np.ones(len(classes))
    shifts = []
    for disease, a in latest.items():
        factors[classes.index(disease)] = P["alert_factor"]
        expires = a["raised"] + life
        shifts.append({"disease": disease, "district": district, "factor": P["alert_factor"], "raised": a["raised"],
                       "expires": expires, "reason": f"{a['method']} outbreak alert for {disease} in {district} "
                       f"raised {a['raised']}: prior x{P['alert_factor']} until {expires}"})
    return {"prior": apply_factors(prior, factors), "factors": factors, "shifts": shifts}


def apply_factors(p, factors) -> np.ndarray:
    """Multiply by the factors and renormalise."""
    shifted = np.asarray(p) * factors
    return shifted / shifted.sum()

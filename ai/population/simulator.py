"""Simulated district surveillance counts: Poisson noise, a weekly reporting pattern, the normal post-monsoon dengue
rise and injected outbreaks with known start days. Always simulated, never real data."""
import numpy as np

from ai.config import CFG

S = CFG["simulator"]
LABEL = "SIMULATED surveillance data (not real counts)"


def _place(rng, busy: np.ndarray, n: int) -> list:
    """n outbreaks at random district, disease and start day; a new one never touches an earlier one's window."""
    days, tol, outbreaks = S["days"], CFG["ears"]["tolerance"], []
    while len(outbreaks) < n:
        duration = int(rng.integers(S["duration"][0], S["duration"][1] + 1))
        d, k = int(rng.integers(S["districts"])), int(rng.integers(len(S["diseases"])))
        start = int(rng.integers(S["min_start"], days - duration + 1))
        if busy[d, k, start:start + duration + tol].any():
            continue
        busy[d, k, start:start + duration + tol] = True
        outbreaks.append({"district": d, "disease": S["diseases"][k], "start": start, "end": start + duration - 1,
                          "magnitude": float(rng.uniform(*S["magnitude"]))})
    return outbreaks


def simulate(seed: int, n_outbreaks: int | None = None) -> dict:
    """counts (districts, diseases, days), the injected outbreaks and a label; seeded, so the same every time."""
    rng = np.random.default_rng(seed)
    D, T, diseases = S["districts"], S["days"], S["diseases"]
    lo, hi = np.array([S["base_rate"][k] for k in diseases]).T
    rate = rng.uniform(lo, hi, (D, len(diseases)))[:, :, None] * np.array(S["week"])[np.arange(T) % 7]
    season = S["dengue_season"]
    rate[:, diseases.index("Dengue")] *= 1 + season["amplitude"] * np.exp(
        -0.5 * ((np.arange(T) - season["centre"]) / season["width"]) ** 2)
    n = int(rng.integers(S["outbreaks"][0], S["outbreaks"][1] + 1)) if n_outbreaks is None else n_outbreaks
    outbreaks = _place(rng, np.zeros(rate.shape, bool), n)
    for o in outbreaks:
        length = o["end"] - o["start"] + 1
        rate[o["district"], diseases.index(o["disease"]), o["start"]:o["end"] + 1] *= (
            1 + o["magnitude"] * np.minimum(1, np.arange(1, length + 1) / S["ramp_days"]))
    return {"counts": rng.poisson(rate), "diseases": diseases, "outbreaks": outbreaks, "label": LABEL, "simulated": True}

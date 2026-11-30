"""Map English or Roman Urdu text to symptom ids; a plain "bukhar" is resolved by temperature or flagged."""
import json
import re

from ai.config import CFG, ROOT

P = CFG["parser"]
VOCAB = json.loads((ROOT / CFG["paths"]["vocab"]).read_text(encoding="utf-8"))
FEVER = VOCAB["fever"]
PLAUSIBLE = {"c": (34.0, 43.0), "f": (93.0, 110.0)}  # body temperatures; other numbers (days, pulse, BP) are ignored

TERMS = {t.lower(): [v["id"]] for v in VOCAB["symptoms"] for t in (v["display"], *v["en"], *v["ur"])}
TERMS |= {t: m["ids"] for m in VOCAB["multi"] for t in m["terms"]}
TERMS |= {t: ["fever"] for t in FEVER["terms"]}
# Longest terms first, so "tez bukhar" wins over "bukhar" and "kharish wale dane" over "kharish".
PATTERN = re.compile(r"\b(" + "|".join(map(re.escape, sorted(TERMS, key=len, reverse=True))) + r")\b")
TEMP = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:°|deg(?:rees?)?)?\s*([cf])?\b")


def is_high(value: float, unit: str | None = None) -> bool | None:
    """True or False against the fever cut point; None when the number is not a body temperature."""
    unit = unit or ("c" if value < 50 else "f")
    lo, hi = PLAUSIBLE[unit]
    return value >= P[f"fever_high_{unit}"] if lo <= value <= hi else None


def parse(text: str, temperature: float | None = None) -> dict:
    """Return present symptom ids and, for a plain fever with no temperature, the question to ask."""
    text = text.lower()
    ids = {i for m in PATTERN.finditer(text) for i in TERMS[m.group(1)]}
    ambiguous = None
    if "fever" in ids:
        ids.discard("fever")
        if not ids & {FEVER["high"], FEVER["mild"]}:
            readings = [is_high(float(v), u or None) for v, u in TEMP.findall(text)]
            if temperature is not None:
                readings = [is_high(temperature)]  # a measured vital beats a number in the text
            readings = [r for r in readings if r is not None]
            if readings:
                ids.add(FEVER["high"] if any(readings) else FEVER["mild"])
            else:
                ambiguous = {"options": [FEVER["high"], FEVER["mild"]], "question": FEVER["question"]}
    return {"present": sorted(ids), "ambiguous": ambiguous}

"""Summarise a pasted clinical note by rules: the key facts found in it, its symptoms and medicines, and the items
a clinician would expect that it never mentions. No language model; every fact is a pattern match you can read."""
import re

from ai.reasoning.meds import check, parse_line
from ai.reasoning.symptom_parser import parse

PATTERNS = {
    "age": r"\b(\d{1,3})\s*(?:y/?o|yo|years?(?:\s*old)?|saal|sal)\b|\bage\s*[:=]?\s*(\d{1,3})\b",
    "sex": r"\b(male|female|man|woman|boy|girl)\b",
    "blood pressure": r"\b(?:bp|blood pressure)\s*[:=]?\s*(\d{2,3}\s*/\s*\d{2,3})",
    "pulse": r"\b(?:pulse|hr|heart rate)\s*[:=]?\s*(\d{2,3})\b",
    "temperature": r"\btemp(?:erature)?\s*[:=]?\s*(\d{2,3}(?:\.\d)?\s*°?\s*[cf]?)",
    "oxygen saturation": r"\b(?:spo2|sats?|saturation)\s*[:=]?\s*(\d{2,3})\s*%?",
    "respiration rate": r"\b(?:rr|resp(?:iratory)?\s*rate)\s*[:=]?\s*(\d{1,2})\b",
    "allergies": r"\ballerg\w*\s*[:=]?\s*([^.\n;]+)",
    "duration": r"\b(?:for|since)\s+(\d+\s*(?:days?|weeks?|months?|din|hafta|hafte))",
}
EXPECTED = ("age", "sex", "blood pressure", "pulse", "temperature", "oxygen saturation", "respiration rate",
            "allergies", "duration")
NONE_WORDS = {"none", "no", "nil", "nkda", "nka"}


def summarise(text: str) -> dict:
    """facts found, parsed symptoms, the medicines in the note with their check, and what is missing."""
    found = {}
    for name, pattern in PATTERNS.items():
        if m := re.search(pattern, text, re.I):
            found[name] = next(g for g in m.groups() if g).strip()
    allergies = [] if found.get("allergies", "").lower() in NONE_WORDS else re.split(
        r",|\band\b", found.get("allergies", ""), flags=re.I)
    lines = [ln for ln in re.split(r"[;\n]", text) if parse_line(ln)["ingredients"]]
    symptoms = parse(text)
    missing = [f for f in EXPECTED if f not in found]
    if not lines:
        missing.append("current medicines")
    if found.get("sex", "female").lower() in {"female", "woman", "girl"}:
        missing.append("pregnancy status")
    if not symptoms["present"] + symptoms["triage_present"]:
        missing.append("main complaint")
    return {"facts": found, "symptoms": symptoms, "missing": missing,
            "medicines": check("\n".join(lines), [a.strip() for a in allergies if a.strip()]) if lines else None}

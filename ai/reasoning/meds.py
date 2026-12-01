"""Check a typed prescription: brand names, daily totals against label maxima, allergies and interactions.
It only reads what the doctor wrote and never proposes a dose."""
import json
import math
import re
from itertools import combinations

from ai.config import ROOT

MEDS = json.loads((ROOT / "kb" / "medications.json").read_text(encoding="utf-8"))
INGREDIENTS = MEDS["ingredients"]
NAMES = {n: [n] for n in INGREDIENTS} | MEDS["aliases"] | {n: b["ingredients"] for n, b in MEDS["brands"].items()}
NAME = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, sorted(NAMES, key=len, reverse=True))))

COUNT = {"one": 1, "two": 2, "three": 3, "four": 4, "ek": 1, "once": 1, "do": 2, "twice": 2, "teen": 3, "thrice": 3,
         "char": 4, "chaar": 4, "paanch": 5, "che": 6}
N = r"(\d+|%s)" % "|".join(COUNT)
ABBREVIATIONS = {"od": 1, "bd": 2, "bid": 2, "tds": 3, "tid": 3, "qid": 4, "qds": 4}
STRENGTH = re.compile(r"(\d+(?:\.\d+)?)\s*(mcg|mg|gm|g)\b")
UNIT_MG = {"mcg": 0.001, "mg": 1, "gm": 1000, "g": 1000}
UNITS = re.compile(r"(\d+/\d+|\d+(?:\.\d+)?|half|aadhi|%s)\s*(?:tablets?|tabs?|capsules?|caps?|goliyan|goli)\b"
                   % "|".join(COUNT))
# each pattern captures the count; "hours" patterns capture the gap between doses instead
PER_DAY = [re.compile(p) for p in (
    r"\b(%s)\b" % "|".join(ABBREVIATIONS),
    r"\b(once|twice|thrice) (?:daily|a day)\b",
    rf"\b{N} times (?:a day|per day|daily)\b",
    rf"\bdin (?:mein|me|main) {N} (?:baar|bar|dafa|martaba)\b",
)]
HOURS = re.compile(rf"\b(?:every|har) {N} ?(?:hours?|hrs?|h|ghante|ghanta|ghantay)\b")
DURATION = re.compile(r"\b\d+ ?(?:days?|din|weeks?|haftay?)\b")
# a number left over after the parts above could be a tablet count we did not understand
LEFTOVER = re.compile(r"\d|\b(?:two|three|four|do|teen|char|chaar|double|dedh|dhai)\b")


def resolve(name: str) -> list[str]:
    """Ingredients of a brand, ingredient or alias; empty when unknown."""
    return NAMES.get(name.strip().lower(), [])


def _number(text: str) -> float:
    if "/" in text:
        a, b = text.split("/")
        return int(a) / int(b)
    return 0.5 if text in ("half", "aadhi") else COUNT.get(text) or float(text)


def _per_day(text: str) -> int | None:
    """Doses in 24 hours; None when no frequency, or more than one, is written."""
    found = [ABBREVIATIONS.get(m) or int(_number(m)) for p in PER_DAY for m in p.findall(text)]
    found += [math.ceil(24 / _number(m)) for m in HOURS.findall(text) if _number(m)]
    return found[0] if len(found) == 1 else None


def parse_line(line: str) -> dict:
    """One prescription line. mg is the strength of one unit, None when the amount per dose is not certain
    (combination, two medicines, liquid, no strength or several, or a number that cannot be placed)."""
    text = line.lower()
    names = NAME.findall(text)
    ingredients = [i for n in names for i in NAMES[n]]
    strengths, units, rest = STRENGTH.findall(text), UNITS.findall(text), text
    for pattern in (NAME, STRENGTH, UNITS, *PER_DAY, HOURS, DURATION):
        rest = pattern.sub(" ", rest)
    clear = len(names) == len(ingredients) == len(strengths) == 1 and len(units) <= 1 and not LEFTOVER.search(rest)
    return {"text": line.strip(), "ingredients": ingredients,
            "mg": float(strengths[0][0]) * UNIT_MG[strengths[0][1]] if clear else None,
            "units": _number(units[0]) if units else 1, "per_day": _per_day(text)}


def interaction(a: str, b: str) -> str | None:
    """The effect when two different ingredients interact."""
    if a == b:
        return None
    tags_a, tags_b = ({i, *INGREDIENTS[i]["classes"]} for i in (a, b))
    return next((r["effect"] for r in MEDS["interactions"]
                 if (r["a"] in tags_a and r["b"] in tags_b) or (r["b"] in tags_a and r["a"] in tags_b)), None)


def allergy_terms(allergies) -> tuple[dict, list]:
    """Map each allergy (brand, ingredient or class) to the tags it forbids; also return the unknown ones."""
    classes = {c for i in INGREDIENTS.values() for c in i["classes"]}
    terms = {a.strip().lower(): set(resolve(a)) or {a.strip().lower()} & classes for a in allergies}
    return {a: t for a, t in terms.items() if t}, [a for a, t in terms.items() if not t]


def allergy_to(ingredient: str, terms: dict) -> str | None:
    return next((a for a, t in terms.items() if t & {ingredient, *INGREDIENTS[ingredient]["classes"]}), None)


def _daily(ingredient: str, lines: list) -> dict:
    """Daily total of one ingredient against its verified maximum."""
    entry = INGREDIENTS[ingredient]
    amounts = [ln["mg"] * ln["units"] * ln["per_day"] if ln["mg"] and ln["per_day"] else None
               for ln in lines if ingredient in ln["ingredients"]]
    total = sum(a for a in amounts if a is not None)
    limit = entry["daily_max_mg"] if entry["max_verified"] else None
    if limit is None:
        status = "unverified_maximum"
    elif total > limit:
        status = "exceeds"
    else:
        status = "cannot_verify" if None in amounts else "within_maximum"
    return {"ingredient": ingredient, "total_mg": total, "complete": None not in amounts, "max_mg": limit,
            "status": status, "source": entry["max_source"], "note": entry["note"]}


def check(prescription: str, allergies=()) -> dict:
    """Check a prescription written one medicine per line (or separated by semicolons)."""
    lines = [parse_line(t) for t in re.split(r"[;\n]", prescription) if t.strip()]
    ingredients = [i for ln in lines for i in ln["ingredients"]]
    unique = sorted(set(ingredients))
    terms, unknown = allergy_terms(allergies)
    return {"lines": lines,
            "daily": [_daily(i, lines) for i in unique],
            "duplicates": [i for i in unique if ingredients.count(i) > 1],
            "allergies": [{"ingredient": i, "allergy": a} for i in unique if (a := allergy_to(i, terms))],
            "interactions": [{"medicines": [a, b], "effect": e} for a, b in combinations(unique, 2)
                             if (e := interaction(a, b))],
            "unrecognised": [ln["text"] for ln in lines if not ln["ingredients"]],
            "unrecognised_allergies": unknown}

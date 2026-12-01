"""Map English or Roman Urdu text to present (+1) and said-no (-1) symptom ids, with negation and fever handling.

"present" and "absent" are model inputs. "triage_present" and "triage_absent" are red flag symptoms for the
triage rules only and must not be put into the model vector."""
import json
import re

from ai.config import CFG, ROOT

P = CFG["parser"]
VOCAB = json.loads((ROOT / CFG["paths"]["vocab"]).read_text(encoding="utf-8"))
FEVER, NEG = VOCAB["fever"], VOCAB["negation"]
PLAUSIBLE = {"c": (34.0, 43.0), "f": (93.0, 110.0)}  # body temperatures; other numbers (days, pulse, BP) are ignored
PUNCT = ",.;!?"

TRIAGE_ONLY = {v["id"] for v in VOCAB["triage_only"]}
TERMS = {t.lower(): [v["id"]] for v in VOCAB["symptoms"] + VOCAB["triage_only"] for t in (v["display"], *v["en"], *v["ur"])}
TERMS |= {t: m["ids"] for m in VOCAB["multi"] for t in m["terms"]}
TERMS |= {t: [FEVER["id"]] for t in FEVER["terms"]}
KIND = {t: kind for kind in ("before", "after", "conjunctions", "boundaries") for t in NEG[kind]} | dict.fromkeys(TERMS, "sym")
STEMS = tuple(NEG["exceptions"])


def _alternation(words) -> str:
    """Regex alternation with the longest phrases first."""
    return "|".join(map(re.escape, sorted(words, key=len, reverse=True)))


# Whole phrases first, so "tez bukhar" beats "bukhar", "bilkul nahi" beats "nahi", and symptom phrases that
# contain a negator ("bhook nahi lagti", "no energy") stay whole. Stop verbs match as stems ("ruk" in "rukti").
TOKEN = re.compile(rf"\b(?:{_alternation(KIND)})\b|\b(?:{_alternation(STEMS)})\w*|[{PUNCT}]|\d+(?:\.\d+)?|\w+")
TEMP = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:°|deg(?:rees?)?)?\s*([cf])?\b")


def is_high(value: float, unit: str | None = None) -> bool | None:
    """True or False against the fever cut point; None when the number is not a body temperature."""
    unit = unit or ("c" if value < 50 else "f")
    lo, hi = PLAUSIBLE[unit]
    return value >= P[f"fever_high_{unit}"] if lo <= value <= hi else None


def _stopping(toks: list, i: int) -> bool:
    """A stop or reduce word next to an Urdu negator ("kam nahi", "nahi utar raha") keeps the symptom present."""
    return any(kind == "exceptions" for kind, _ in toks[max(i - 1, 0):i] + toks[i + 1:i + 3])


def _kind(tok: str) -> str:
    """Token class: sym, before, after, conjunctions, boundaries, exceptions or other."""
    if tok in PUNCT:
        return "boundaries"
    return KIND.get(tok) or ("exceptions" if tok.startswith(STEMS) else "other")


def _states(text: str) -> dict[str, int]:
    """Symptom id to +1 or -1; English negators reach forward to the clause end, Urdu ones back over a
    chain of symptoms joined only by conjunctions ("khansi aur bukhar nahi"), starting up to 2 words back."""
    toks = [(_kind(t), t) for t in TOKEN.findall(text.lower())]
    state, scope, last, chain = {}, False, None, []
    for i, (kind, tok) in enumerate(toks):
        if kind == "boundaries":
            scope, last, chain = False, None, []
        elif kind == "before":
            scope = True
        elif kind == "sym":
            joined = last is not None and i - last > 1 and all(k == "conjunctions" for k, _ in toks[last + 1:i])
            chain, last = (chain if joined else []) + TERMS[tok], i
            state |= dict.fromkeys(TERMS[tok], -1 if scope else 1)
        elif kind == "after" and last is not None and i - last <= 2 and not _stopping(toks, i):
            state |= dict.fromkeys(chain, -1)
    return state


def parse(text: str, temperature: float | None = None) -> dict:
    """Return present and said-no symptom ids (model and triage-only apart) and, for a plain fever with no temperature, the question to ask."""
    state = _states(text)
    fever, high, mild = state.pop(FEVER["id"], None), FEVER["high"], FEVER["mild"]
    ambiguous = None
    if fever == -1:
        state.setdefault(high, -1)
        state.setdefault(mild, -1)
    elif fever == 1 and high not in state and mild not in state:
        readings = [is_high(temperature)] if temperature is not None else [  # a measured vital beats the text
            is_high(float(v), u or None) for v, u in TEMP.findall(text.lower())]
        readings = [r for r in readings if r is not None]
        if readings:
            state[high if any(readings) else mild] = 1
        else:
            ambiguous = {"options": [high, mild], "question": FEVER["question"]}
    ids = {(name, only): sorted(k for k, v in state.items() if v == sign and (k in TRIAGE_ONLY) == only)
           for name, sign in (("present", 1), ("absent", -1)) for only in (False, True)}
    return {**{f"triage_{name}" if only else name: found for (name, only), found in ids.items()},
            "ambiguous": ambiguous}

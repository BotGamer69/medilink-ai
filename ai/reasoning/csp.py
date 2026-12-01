"""Treatment options as a constraint satisfaction problem: one variable per slot of kb/treatments.yaml,
unary constraints from the patient, binary constraints between chosen medicines; backtracking with
forward checking and minimum remaining values."""
import yaml

from ai.config import ROOT
from ai.reasoning.meds import allergy_terms, allergy_to, interaction, resolve

KB = yaml.safe_load((ROOT / "kb" / "treatments.yaml").read_text(encoding="utf-8"))
TREATMENTS = KB["diseases"]
LIMITS = {"min_age": ("age", "age under {}"), "min_weight_kg": ("weight", "weight under {} kg")}


def _pregnancy(rule, patient: dict) -> str | None:
    """A recorded pregnancy counts at any age. Unknown status counts only for someone who could be a female of
    child-bearing age; then unknown status or week counts against the option."""
    (youngest, oldest), age = KB["pregnancy_ages"], patient.get("age")
    if patient.get("pregnant") is not True and (patient.get("sex") == "male" or patient.get("pregnant") is False
                                                or (age is not None and not youngest <= age < oldest + 1)):
        return None
    if not patient.get("pregnant"):
        return "pregnancy status unknown"
    if rule == "avoid":
        return "avoid in pregnancy"
    (kind, limit), week = next(iter(rule.items())), patient.get("pregnancy_week")
    if week is None:
        return "pregnancy week unknown"
    if kind == "from_week":
        return f"avoid from pregnancy week {limit}" if week >= limit else None
    return f"avoid before pregnancy week {limit}" if week < limit else None


def _violation(option: dict, patient: dict, allergies: dict, current: list) -> str | None:
    """The first constraint this patient breaks for this option."""
    if "avoid" in option:
        return f"not for this disease: {option['avoid']}"
    for i in option["ingredients"]:
        if a := allergy_to(i, allergies):
            return f"allergy: {a}"
    if "pregnancy" in option and (reason := _pregnancy(option["pregnancy"], patient)):
        return reason
    for key, (field, text) in LIMITS.items():
        if key in option and patient.get(field) is not None and patient[field] < option[key]:
            return text.format(option[key])
    for key, field, label in (("avoid_conditions", "conditions", "condition"),
                              ("avoid_symptoms", "symptoms", "symptom present")):
        if hit := sorted(set(option.get(key, ())) & set(patient.get(field, ()))):
            return f"{label}: {hit[0]}"
    for i in option["ingredients"]:
        for other in current:
            if effect := interaction(i, other):
                return f"interaction with current medicine {other}: {effect}"
    return None


def _clash(a: dict | None, b: dict | None) -> str | None:
    """Interaction effect between two chosen options; None (an empty optional slot) clashes with nothing."""
    if a is None or b is None:
        return None
    return next((e for i in a["ingredients"] for j in b["ingredients"] if (e := interaction(i, j))), None)


def _search(domains: dict, plan: dict) -> dict | None:
    open_slots = [v for v in domains if v not in plan]
    if not open_slots:
        return plan
    var = min(open_slots, key=lambda v: len(domains[v]))
    for value in domains[var]:
        pruned = {v: [o for o in domains[v] if not _clash(value, o)] for v in open_slots if v != var}
        if all(pruned.values()) and (found := _search(domains | pruned, plan | {var: value})) is not None:
            return found
    return None


def _result(plan=None, reason=None, eliminated=(), **extra) -> dict:
    return {"refer": plan is None, "reason": reason, "plan": plan, "eliminated": list(eliminated), **extra}


def solve(diseases: list, patient: dict, triage_level: str = "ROUTINE", news2_risk: str | None = None,
          table: dict = TREATMENTS) -> dict:
    """Plan for the doctor's chosen diseases. patient: age, weight (kg), sex, pregnant, pregnancy_week, allergies,
    conditions, symptoms, current_medicines. Any red flag or a high NEWS2 forces referral. "confirm" flags the
    chosen options whose age or weight limit could not be checked."""
    if news2_risk == "high" or triage_level != "ROUTINE":
        return _result(reason="NEWS2 high: refer" if news2_risk == "high" else f"red flag ({triage_level}): refer")
    if missing := [d for d in diseases if d not in table]:
        return _result(reason=f"no treatment table for {', '.join(missing)}: refer")
    allergies, unknown_allergies = allergy_terms(patient.get("allergies", ()))
    medicines = patient.get("current_medicines", ())
    current = [i for m in medicines for i in resolve(m)]
    unknown = {"unrecognised_allergies": unknown_allergies,
               "unrecognised_medicines": [m for m in medicines if not resolve(m)]}

    domains, eliminated, options, empty = {}, [], [], []
    for d in diseases:
        for slot in table[d]:
            var, domains_left = f"{d}: {slot['slot']}", []
            for o in slot["options"]:
                options.append((var, o))
                if reason := _violation(o, patient, allergies, current):
                    eliminated.append({"slot": var, "option": o["label"], "constraint": reason,
                                       "sources": [o["source"], *o.get("limits", ())]})
                else:
                    domains_left.append(o)
            domains[var] = domains_left + [None] * bool(slot.get("optional"))
            if not domains[var]:
                empty.append(var)
    if empty:
        return _result(reason=f"no safe option for {', '.join(empty)}: refer", eliminated=eliminated, **unknown)
    found = _search(domains, {})
    if found is None:
        return _result(reason="no combination without an interaction: refer", eliminated=eliminated, **unknown)
    for var, o in options:
        if o in domains[var] and o != found[var]:
            for other, chosen in found.items():
                if other != var and (effect := _clash(o, chosen)):
                    eliminated.append({"slot": var, "option": o["label"], "sources": [o["source"]],
                                       "constraint": f"interaction with chosen {chosen['label']}: {effect}"})
                    break
    plan = {var: found[var]["label"] for var in domains if found[var]}
    confirm = {var: "confirm age/weight before use" for var in plan
               if any(key in found[var] and patient.get(field) is None for key, (field, _) in LIMITS.items())}
    return _result(plan, eliminated=eliminated, confirm=confirm, **unknown)

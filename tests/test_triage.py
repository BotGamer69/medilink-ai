import pytest

from ai.reasoning.info_gain import SYMPTOMS
from ai.reasoning.symptom_parser import VOCAB, parse
from ai.reasoning.triage import RULES, triage


FACTS = {f for r in RULES for f in r.get("all", []) + r.get("any", [])}


def test_rules_have_unique_ids_sources_and_reachable_facts():
    assert len({r["id"] for r in RULES}) == len(RULES) == 28
    assert all(r["source"].startswith("https://") for r in RULES)
    known = {*SYMPTOMS, "diabetes", "news2_high", "news2_medium", "news2_red_score", "news2_not_valid",
             "bp_crisis", "severe_headache", "pregnancy_bp_high", "pregnancy_bp_severe", "glucose_low", "glucose_very_low"} | {r["then"] for r in RULES}
    assert FACTS <= known


@pytest.mark.parametrize("symptom", sorted(FACTS & set(SYMPTOMS)))
def test_every_red_flag_symptom_is_parseable(symptom):
    if symptom in (VOCAB["fever"]["high"], VOCAB["fever"]["mild"]):
        entry = {"en": ["high temperature"], "ur": ["tez bukhar"]}
    else:
        entry = next(v for v in VOCAB["symptoms"] + VOCAB["triage_only"] if v["id"] == symptom)
    for term in entry["en"] + entry["ur"]:
        found = parse(term)
        assert symptom in found["present"] + found["triage_present"], term


def test_forward_chaining_proof():
    result = triage({"high_fever", "altered_sensorium", "cough"})
    assert result["level"] == "EMERGENCY"
    steps = {s["rule"]: s for s in result["proof"]}
    assert list(steps) == ["sudden_confusion", "confusion_with_fever"]
    assert steps["confusion_with_fever"]["because"] == ["acute_confusion", "high_fever"]  # built on the first step
    assert steps["confusion_with_fever"]["concludes"] == "possible_sepsis" and steps["confusion_with_fever"]["source"]


def test_intermediate_conclusion_alone_does_not_raise_the_level():
    result = triage({"high_fever", "pain_behind_the_eyes"})
    assert result["level"] == "ROUTINE" and [s["concludes"] for s in result["proof"]] == ["possible_dengue"]


@pytest.mark.parametrize("facts,level", [
    (set(), "ROUTINE"),
    ({"cough"}, "ROUTINE"),
    ({"yellowing_of_eyes"}, "URGENT"),
    ({"news2_red_score"}, "URGENT"),
    ({"news2_high"}, "EMERGENCY"),
    ({"chest_pain"}, "URGENT"),
    ({"chest_pain", "sweating"}, "EMERGENCY"),
    ({"high_fever", "pain_behind_the_eyes", "vomiting"}, "EMERGENCY"),
    ({"dehydration", "altered_sensorium"}, "EMERGENCY"),
    ({"polyuria", "vomiting"}, "ROUTINE"),
    ({"diabetes", "polyuria", "vomiting"}, "EMERGENCY"),
])
def test_levels(facts, level):
    assert triage(facts)["level"] == level

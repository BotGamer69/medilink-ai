import pytest

from ai.data_prep import load_splits
from ai.reasoning.csp import TREATMENTS, solve
from ai.reasoning.meds import MEDS

UTI = "Urinary tract infection"
ADULT = {"age": 30, "sex": "female", "pregnant": False}


def struck(result):
    return {e["option"]: e["constraint"] for e in result["eliminated"]}


def test_table_uses_dataset_names_and_known_ingredients():
    assert len(TREATMENTS) == 10 and set(TREATMENTS) <= set(load_splits(42)[1]) and "Heart attack" not in TREATMENTS
    options = [o for slots in TREATMENTS.values() for s in slots for o in s["options"]]
    assert {i for o in options for i in o["ingredients"]} <= set(MEDS["ingredients"])
    assert all(o["source"].startswith("https://") for o in options)


@pytest.mark.parametrize("week,removed,chosen", [
    (8, {"Trimethoprim", "Ciprofloxacin"}, "Nitrofurantoin"),
    (20, {"Ciprofloxacin"}, "Nitrofurantoin"),
    (34, {"Nitrofurantoin", "Ciprofloxacin"}, "Trimethoprim"),
    (None, {"Nitrofurantoin", "Trimethoprim", "Ciprofloxacin"}, "Cefalexin"),
])
def test_pregnancy_removes_urinary_infection_options(week, removed, chosen):
    result = solve([UTI], {**ADULT, "pregnant": True, "pregnancy_week": week})
    assert set(struck(result)) == removed and all("pregnan" in c for c in struck(result).values())
    assert list(result["plan"].values()) == [chosen] and not result["refer"]


@pytest.mark.parametrize("patient,possibly_pregnant", [
    ({"age": 30, "sex": "female"}, True),
    ({"age": 12, "sex": "female"}, True),
    ({"age": 50, "sex": "female"}, True),
    ({"age": 50.5, "sex": "female"}, True),
    ({"sex": "female"}, True),
    ({"age": 30}, True),
    ({}, True),
    ({"age": 11, "sex": "female"}, False),
    ({"age": 51, "sex": "female"}, False),
    ({"age": 70}, False),
    ({"age": 30, "sex": "male"}, False),
    ({"sex": "male"}, False),
    ({"sex": "female", "pregnant": False}, False),
    ({"age": 11, "sex": "female", "pregnant": False}, False),
])
def test_unknown_pregnancy_status_counts_only_where_pregnancy_is_possible(patient, possibly_pregnant):
    result = solve(["Hypertension"], patient)
    assert result["refer"] is possibly_pregnant
    assert set(struck(result).values()) == ({"pregnancy status unknown"} if possibly_pregnant else set())


@pytest.mark.parametrize("patient,flagged", [
    ({"sex": "male"}, ["Pneumonia: antibiotic"]),
    ({"sex": "male", "age": 40}, []),
])
def test_unknown_age_keeps_the_option_and_asks_to_confirm(patient, flagged):
    result = solve(["Pneumonia"], {**patient, "allergies": ["penicillin"]})
    assert result["plan"] == {"Pneumonia: antibiotic": "Doxycycline"}
    assert result["confirm"] == dict.fromkeys(flagged, "confirm age/weight before use")


@pytest.mark.parametrize("weight,kept,flagged", [(None, True, True), (5, True, False), (4.9, False, False)])
def test_weight_limit(weight, kept, flagged):
    result = solve(["Malaria"], {**ADULT, "weight": weight})
    antimalarial = "Malaria: antimalarial (confirm species by test)"
    assert result["plan"][antimalarial].startswith("Artemether" if kept else "Chloroquine")
    assert (antimalarial in result["confirm"]) is flagged


def test_allergy_disease_age_and_current_medicine_constraints():
    result = solve(["Pneumonia"], {**ADULT, "allergies": ["penicillin"]})
    assert struck(result)["Amoxicillin"] == "allergy: penicillin" and result["plan"]["Pneumonia: antibiotic"] == "Doxycycline"
    assert set(struck(solve(["Dengue"], ADULT))) == {"Ibuprofen", "Aspirin"}
    assert struck(solve(["Pneumonia"], {**ADULT, "age": 9}))["Doxycycline"] == "age under 12"
    result = solve(["Hypertension"], {**ADULT, "current_medicines": ["cozaar"]})
    assert "interaction" in struck(result)["Lisinopril"]


def test_optional_slot_may_stay_empty():
    result = solve(["Gastroenteritis"], {**ADULT, "symptoms": ["bloody_stool"]})
    assert not result["refer"] and list(result["plan"].values()) == ["Oral rehydration salts"]
    assert struck(result)["Loperamide"] == "symptom present: bloody_stool"


@pytest.mark.parametrize("kwargs", [{"triage_level": "EMERGENCY"}, {"triage_level": "URGENT"}, {"news2_risk": "high"}])
def test_red_flag_or_high_news2_forces_referral(kwargs):
    result = solve(["Dengue"], ADULT, **kwargs)
    assert result["refer"] and result["plan"] is None and result["reason"]


def test_disease_without_a_table_is_referred():
    result = solve(["Heart attack"], ADULT)
    assert result["refer"] and "Heart attack" in result["reason"]


def slot(name, *drugs):
    return {"slot": name, "options": [{"label": d, "ingredients": [d], "source": "x"} for d in drugs]}


def test_search_backtracks_and_forward_checks_interacting_choices():
    # ibuprofen is tried first but wipes out the other slot, so the search must back up to paracetamol
    table = {"d": [slot("a", "ibuprofen", "paracetamol"), slot("b", "aspirin", "lisinopril")]}
    table["d"][1]["options"][0]["ingredients"] = ["naproxen"]
    result = solve(["d"], ADULT, table=table)
    assert result["plan"] == {"d: a": "paracetamol", "d: b": "aspirin"}
    assert "interaction" in struck(result)["ibuprofen"]


def test_no_consistent_assignment_refers():
    result = solve(["d"], ADULT, table={"d": [slot("a", "ibuprofen"), slot("b", "lisinopril")]})
    assert result["refer"] and result["plan"] is None


@pytest.mark.parametrize("patient", [
    {"age": 11, "sex": "female"}, {"age": 13}, {"age": 51, "sex": "female"}, {"age": 70}, {"age": 30, "sex": "male"}])
def test_a_recorded_pregnancy_counts_at_any_age(patient):
    result = solve([UTI], {**patient, "pregnant": True, "pregnancy_week": 20})
    assert set(struck(result)) == {"Ciprofloxacin"} and all("pregnan" in c for c in struck(result).values())

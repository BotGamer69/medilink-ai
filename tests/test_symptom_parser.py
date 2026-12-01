import pytest

from ai.reasoning.symptom_parser import FEVER, parse

FEVERS = ["high_fever", "mild_fever"]


def result(present=(), absent=(), triage_present=(), triage_absent=()):
    return {"present": list(present), "absent": list(absent), "triage_present": list(triage_present),
            "triage_absent": list(triage_absent), "ambiguous": None}


@pytest.mark.parametrize("text, temperature, present", [
    ("102 bukhar", None, ["high_fever"]),
    ("99 bukhar", None, ["mild_fever"]),
    ("38.9 C fever", None, ["high_fever"]),
    ("bukhar 100 tak gaya", None, ["mild_fever"]),
    ("101 bukhar", None, ["high_fever"]),            # cut point is inclusive
    ("100.9 F bukhar", None, ["mild_fever"]),
    ("38.3 C bukhar", None, ["high_fever"]),
    ("bukhar hai", 38.5, ["high_fever"]),            # vitals temperature in Celsius
    ("bukhar hai", 37.6, ["mild_fever"]),
    ("103 bukhar", 37.6, ["mild_fever"]),            # a measured vital beats the number in the text
    ("tez bukhar", None, ["high_fever"]),
    ("halka bukhar aur 103", None, ["mild_fever"]),  # an explicit qualifier is kept
    ("102 bukhar nahi utar raha", None, ["high_fever"]),
    ("jaaray ke saath bukhar", 39.0, ["chills", "high_fever"]),
    ("jaaray ke saath bukhar, 99 tha", None, ["chills", "mild_fever"]),
])
def test_fever_resolved(text, temperature, present):
    assert parse(text, temperature) == result(present)


@pytest.mark.parametrize("text, present", [
    ("bukhar", []),
    ("Bukhaar hai", []),
    ("10 din se bukhar", []),
    ("pulse 120 aur fever", []),
    ("bukhar nahi utar raha", []),                   # not stopping, so still a fever, intensity unknown
    ("jaaray ke saath bukhar", ["chills"]),
])
def test_plain_fever_is_ambiguous(text, present):
    out = parse(text)
    assert out["present"] == present and out["absent"] == []
    assert out["ambiguous"] == {"options": FEVERS, "question": "Bukhar tez hai ya halka?"}
    assert FEVER["question"] == "Bukhar tez hai ya halka?"


@pytest.mark.parametrize("text, present, absent", [
    ("no fever", [], FEVERS),
    ("khansi nahi hai", [], ["cough"]),
    ("ulti nahi aai", [], ["vomiting"]),
    ("dard kam nahi ho raha", [], []),               # bare "dard" is not a symptom; nothing becomes said no
    ("sar dard kam nahi ho raha", ["headache"], []),
    ("ulti nahi ruk rahi", ["vomiting"], []),
    ("sar dard hai lekin bukhar nahi", ["headache"], FEVERS),
    ("bukhar bilkul nahi", [], FEVERS),
    ("khansi nahin", [], ["cough"]),
    ("denies chest pain", [], ["chest_pain"]),
    ("without cough or phlegm", [], ["cough", "phlegm"]),
    ("no fever, khansi hai", ["cough"], FEVERS),     # the comma ends the English negator's reach
    ("never had jaundice", [], ["yellowing_of_eyes", "yellowish_skin"]),
    ("tez bukhar nahi", [], ["high_fever"]),
    ("bhook nahi lagti", ["loss_of_appetite"], []),  # a symptom phrase that contains "nahi"
    ("no energy", ["lethargy"], []),
    ("nahi, khansi hai", ["cough"], []),             # an Urdu negator before a symptom does nothing
    # inflected stop verbs keep the symptom present
    ("ulti nahi rukti", ["vomiting"], []),
    ("ulti nahi ruki", ["vomiting"], []),
    ("102 bukhar nahi utra", ["high_fever"], []),
    ("102 bukhar nahi utarta", ["high_fever"], []),
    ("khansi nahi ja rahi", ["cough"], []),
    ("khansi nahi jati", ["cough"], []),
    ("sar dard thik nahi hua", ["headache"], []),
    ("kamar dard nahi hai", [], ["back_pain"]),      # "kamar" is part of a symptom phrase, not the stem "kam"
    # coordinated negation
    ("khansi aur bukhar nahi", [], ["cough"] + FEVERS),
    ("ulti ya dast nahi", [], ["diarrhoea", "vomiting"]),
    ("sar dard aur khansi aur ulti nahi hai", [], ["cough", "headache", "vomiting"]),
    ("sar dard hai aur bukhar nahi", ["headache"], FEVERS),  # "hai" breaks the chain
    ("sar dard, khansi nahi", ["headache"], ["cough"]),      # a comma ends the chain
    ("khansi aur ulti nahi ruk rahi", ["cough", "vomiting"], []),
])
def test_negation(text, present, absent):
    assert parse(text) == result(present, absent)


@pytest.mark.parametrize("text, present", [
    ("sir dard aur khaansi", ["cough", "headache"]),
    ("peeliya", ["yellowing_of_eyes", "yellowish_skin"]),
    ("Jaundice and dark urine", ["dark_urine", "yellowing_of_eyes", "yellowish_skin"]),
    ("kharish wale dane", ["skin_rash"]),
    ("kharish", ["itching"]),
    ("jaara aur ulti", ["chills", "vomiting"]),
    ("loose motion, khatti dakaar", ["acidity", "diarrhoea"]),
    ("koi masla nahi", []),
])
def test_phrases(text, present):
    assert parse(text)["present"] == present


@pytest.mark.parametrize("text, expected", [
    ("slurred speech and cough", result(["cough"], triage_present=["slurred_speech"])),
    ("gardan akri hui hai aur tez bukhar", result(["high_fever"], triage_present=["stiff_neck"])),
    ("no stiff neck", result(triage_absent=["stiff_neck"])),
    ("khoon ki ulti nahi hui", result(triage_absent=["stomach_bleeding"])),
    ("denies slurred speech or confusion", result(triage_absent=["altered_sensorium", "slurred_speech"])),
    ("behosh nahi hua", result(triage_absent=["coma"])),
    ("mareez hosh mein nahi", result(triage_present=["coma"])),          # the phrase itself contains "nahi"
    ("nazar nahi aata", result(triage_present=["visual_disturbances"])),
    ("pani ki kami nahi", result(triage_absent=["dehydration"])),
    ("pakhanay mein khoon", result(triage_present=["bloody_stool"])),
    ("jism ki ek taraf kamzori", result(triage_present=["weakness_of_one_body_side"])),  # not plain fatigue
    ("zuban larkhara rahi hai", result(triage_present=["slurred_speech"])),
])
def test_red_flag_symptoms_are_for_triage_only(text, expected):
    assert parse(text) == expected

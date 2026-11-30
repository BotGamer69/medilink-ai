import pytest

from ai.reasoning.symptom_parser import FEVER, parse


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
])
def test_fever_resolved(text, temperature, present):
    out = parse(text, temperature)
    assert out == {"present": present, "ambiguous": None}


@pytest.mark.parametrize("text", ["bukhar", "Bukhaar hai", "10 din se bukhar", "pulse 120 aur fever"])
def test_plain_fever_is_ambiguous(text):
    out = parse(text)
    assert out["present"] == []
    assert out["ambiguous"]["question"] == FEVER["question"] == "Bukhar tez hai ya halka?"
    assert out["ambiguous"]["options"] == ["high_fever", "mild_fever"]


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

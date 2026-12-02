import pytest

from ai.reasoning.records import summarise

NOTE = """45 year old male. BP 150/95, pulse 88, temp 38.5 C, SpO2 96%, RR 18.
Bukhar aur sir dard for 3 days, khansi nahi. Allergies: penicillin
Panadol 500mg 1 tablet TDS
"""


def test_extracts_key_facts_symptoms_and_medicines():
    out = summarise(NOTE)
    assert out["facts"] == {"age": "45", "sex": "male", "blood pressure": "150/95", "pulse": "88",
                            "temperature": "38.5 C", "oxygen saturation": "96", "respiration rate": "18",
                            "allergies": "penicillin", "duration": "3 days"}
    assert "headache" in out["symptoms"]["present"] and out["symptoms"]["absent"]
    assert out["medicines"]["daily"][0]["ingredient"] == "paracetamol" and out["missing"] == []


@pytest.mark.parametrize("note,missing", [
    ("female, cough for 2 days", {"age", "blood pressure", "pulse", "temperature", "oxygen saturation",
                                  "respiration rate", "allergies", "current medicines", "pregnancy status"}),
    ("30 year old male with chest pain. Allergies: none. BP 120/80, pulse 80, temp 37, SpO2 98, RR 16, since 2 days",
     {"current medicines"}),
    ("tired", {"age", "sex", "blood pressure", "pulse", "temperature", "oxygen saturation", "respiration rate",
               "allergies", "duration", "current medicines", "pregnancy status", "main complaint"}),
])
def test_lists_what_the_note_does_not_mention(note, missing):
    assert set(summarise(note)["missing"]) == missing


def test_allergy_to_a_prescribed_medicine_is_reported():
    out = summarise("20 year old male. Allergies: ibuprofen\nBrufen 400mg 1 tab BD")
    assert out["medicines"]["allergies"][0]["ingredient"] == "ibuprofen"

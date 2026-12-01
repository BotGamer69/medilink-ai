import pytest

from ai.reasoning.meds import MEDS, check, parse_line


@pytest.mark.parametrize("line,mg,units,per_day", [
    ("Panadol 500mg OD", 500, 1, 1),
    ("Panadol 500 mg BD", 500, 1, 2),
    ("Panadol 500mg 2 tablets TDS", 500, 2, 3),
    ("Panadol 500mg QID", 500, 1, 4),
    ("Panadol 1g every 6 hours", 1000, 1, 4),
    ("Panadol 500mg every 5 hours", 500, 1, 5),  # 4.8 doses fit in a day: count 5
    ("Panadol 500mg din mein 3 baar", 500, 1, 3),
    ("Panadol 500mg din me char dafa", 500, 1, 4),
    ("Panadol 500mg har 8 ghante", 500, 1, 3),
    ("Panadol 500mg 1/2 tab twice daily", 500, 0.5, 2),
    ("Panadol 500mg 3 times a day", 500, 1, 3),
    ("Panadol 500mg SOS", 500, 1, None),
    ("Panadol TDS", None, 1, 3),
    ("Panadol 120mg/5ml 10ml TDS", None, 1, 3),
    ("Panadol 500mg do goli din mein teen baar", 500, 2, 3),
    ("Panadol 500mg two tablets BD for 5 days", 500, 2, 2),
    ("Panadol 500mg 2 TDS", None, 1, 3),  # a number with no unit word: never silently counted as one tablet
    ("Panadol 500mg do TDS", None, 1, 3),
    ("Panadol 500mg 1 1/2 tab TDS", None, 0.5, 3),
])
def test_parse_line(line, mg, units, per_day):
    parsed = parse_line(line)
    assert (parsed["ingredients"], parsed["mg"], parsed["units"], parsed["per_day"]) == (["paracetamol"], mg, units, per_day)


def daily(result, ingredient):
    return next(d for d in result["daily"] if d["ingredient"] == ingredient)


def test_prescription_over_the_daily_maximum_across_brands():
    result = check("Panadol 500mg 2 tablets QID\nCalpol 500mg TDS")
    d = daily(result, "paracetamol")
    assert (d["total_mg"], d["max_mg"], d["status"]) == (5500, 4000, "exceeds") and d["source"]
    assert result["duplicates"] == ["paracetamol"]


@pytest.mark.parametrize("text,ingredient,status", [
    ("Panadol 500mg 2 tablets QID", "paracetamol", "within_maximum"),
    ("Amoxil 500mg TDS", "amoxicillin", "unverified_maximum"),
    ("Amoxil 5000mg QID", "amoxicillin", "unverified_maximum"),
    ("Panadol 500mg SOS", "paracetamol", "cannot_verify"),
    ("Panadol 500mg TDS\nBrufen Duo 1 tab TDS", "paracetamol", "cannot_verify"),  # combination: amount unknown
    ("Panadol 1g QID\nCalpol 1g BD\nFebrol TDS", "paracetamol", "exceeds"),  # the known part alone is too much
])
def test_status(text, ingredient, status):
    assert daily(check(text), ingredient)["status"] == status


def test_unverified_maximum_is_never_declared_within():
    for name, entry in MEDS["ingredients"].items():
        assert entry["max_verified"] == (entry["daily_max_mg"] is not None) == bool(entry["max_source"]), name
        if not entry["max_verified"]:
            d = daily(check(f"{name} 1mg OD"), name)
            assert d["status"] == "unverified_maximum" and d["max_mg"] is None


def test_data_is_complete_and_sourced():
    assert len(MEDS["brands"]) >= 40
    for name, b in MEDS["brands"].items():
        assert set(b["ingredients"]) <= set(MEDS["ingredients"]), name
        assert b["verified"] == bool(b["source"]), name
    assert all(i["source"] for i in MEDS["interactions"])


@pytest.mark.parametrize("allergy,text", [("penicillin", "Augmentin 625mg BD"), ("Brufen", "Brufen 400mg TDS"),
                                          ("nsaid", "Ponstan 500mg TDS"), ("paracetamol", "Calpol 500mg TDS")])
def test_allergy(allergy, text):
    assert check(text, [allergy])["allergies"][0]["allergy"] == allergy.lower()


def test_interactions_unrecognised_lines_and_allergies():
    result = check("Brufen 400mg TDS; Zestril 10mg OD; Wonderpill 5mg OD", ["moonbeams"])
    assert [sorted(i["medicines"]) for i in result["interactions"]] == [["ibuprofen", "lisinopril"]]
    assert result["unrecognised"] == ["Wonderpill 5mg OD"] and result["unrecognised_allergies"] == ["moonbeams"]
    assert [i["medicines"] for i in check("Brufen 400mg BD\nDisprin 300mg OD")["interactions"]] == [["aspirin", "ibuprofen"]]
    assert not check("Brufen 400mg BD\nBrufen 200mg OD")["interactions"]  # same medicine twice is a duplicate

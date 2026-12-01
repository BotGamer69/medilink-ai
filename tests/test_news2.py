import pytest

from ai.reasoning.news2 import news2
from ai.reasoning.triage import triage

NORMAL = {"respiration_rate": 16, "spo2": 98, "on_oxygen": False, "systolic_bp": 120, "pulse": 70,
          "consciousness": "A", "temperature": 37.0}

# Both sides of every band edge on RCP Chart 1: parameter -> [(value, score)]
EDGES = {
    "respiration_rate": [(8, 3), (9, 1), (11, 1), (12, 0), (20, 0), (21, 2), (24, 2), (25, 3)],
    "spo2": [(91, 3), (92, 2), (93, 2), (94, 1), (95, 1), (96, 0)],
    "systolic_bp": [(90, 3), (91, 2), (100, 2), (101, 1), (110, 1), (111, 0), (219, 0), (220, 3)],
    "pulse": [(40, 3), (41, 1), (50, 1), (51, 0), (90, 0), (91, 1), (110, 1), (111, 2), (130, 2), (131, 3)],
    "temperature": [(35.0, 3), (35.1, 1), (36.0, 1), (36.1, 0), (38.0, 0), (38.1, 1), (39.0, 1), (39.1, 2)],
}
# SpO2 scale 2: (spo2, on oxygen, score)
SCALE2 = [(83, False, 3), (84, False, 2), (85, False, 2), (86, False, 1), (87, False, 1), (88, False, 0),
          (92, False, 0), (93, False, 0), (100, False, 0), (83, True, 3), (84, True, 2), (86, True, 1),
          (88, True, 0), (92, True, 0), (93, True, 1), (94, True, 1), (95, True, 2), (96, True, 2), (97, True, 3)]


@pytest.mark.parametrize("name,value,score", [(n, v, s) for n, rows in EDGES.items() for v, s in rows])
def test_band_edges(name, value, score):
    assert news2({**NORMAL, name: value})["scores"][name] == score


@pytest.mark.parametrize("spo2,oxygen,score", SCALE2)
def test_spo2_scale2(spo2, oxygen, score):
    assert news2({**NORMAL, "spo2": spo2, "on_oxygen": oxygen}, scale2=True)["scores"]["spo2"] == score


@pytest.mark.parametrize("name,value,score", [("on_oxygen", False, 0), ("on_oxygen", True, 2),
                                              *[("consciousness", c, 3) for c in "CVPU"], ("consciousness", "A", 0)])
def test_oxygen_and_consciousness(name, value, score):
    assert news2({**NORMAL, name: value})["scores"][name] == score


# RCP Chart 2: aggregate 0-4 low, a 3 in one parameter low-medium, 5-6 medium, 7 or more high
@pytest.mark.parametrize("changes,total,risk,facts", [
    ({}, 0, "low", []),
    ({"respiration_rate": 22, "pulse": 115}, 4, "low", []),
    ({"pulse": 131}, 3, "low-medium", ["news2_red_score"]),
    ({"respiration_rate": 22, "pulse": 115, "temperature": 38.5}, 5, "medium", ["news2_medium"]),
    ({"respiration_rate": 25, "pulse": 131}, 6, "medium", ["news2_medium"]),
    ({"respiration_rate": 25, "pulse": 131, "temperature": 38.5}, 7, "high", ["news2_high"]),
])
def test_response_thresholds(changes, total, risk, facts):
    r = news2({**NORMAL, **changes})
    assert (r["total"], r["risk"], r["facts"], r["complete"]) == (total, risk, facts, True)


def test_missing_readings_are_reported_not_assumed_normal():
    r = news2({"pulse": 140, "spo2": 90})
    assert r["total"] == 6 and not r["complete"]
    assert set(r["missing"]) == {"respiration_rate", "on_oxygen", "systolic_bp", "consciousness", "temperature"}
    assert "spo2" in news2({"spo2": 95}, scale2=True)["missing"]  # scale 2 needs to know about oxygen


def test_readings_are_rounded_to_chart_precision():
    assert news2({**NORMAL, "temperature": 38.05})["scores"]["temperature"] == 1
    assert news2({**NORMAL, "respiration_rate": 20.5})["scores"]["respiration_rate"] == 2


@pytest.mark.parametrize("patient,valid", [
    ({"age": 15}, False), ({"age": 15.9}, False), ({"age": 16}, True), ({"age": 30, "pregnant": True}, False),
    ({"age": 30, "pregnant": False}, True), ({}, True),
])
def test_not_valid_for_children_or_pregnancy_and_never_low(patient, valid):
    r = news2(NORMAL, **patient)
    assert r["risk"] == ("low" if valid else "not_valid")
    assert (r["total"], r["facts"]) == ((0, []) if valid else (None, ["news2_not_valid"]))
    warnings = triage(r["facts"])["warnings"]
    assert warnings == [] if valid else "not a low risk result" in warnings[0]

import numpy as np
import pytest

pytest.importorskip("streamlit")
import app  # noqa: E402
from ai.population.simulator import simulate  # noqa: E402


def test_symptom_order_matches_model_and_questions():
    model, _, _ = app.resources()
    assert model["symptoms"] == app.SYMPTOMS


def test_simulated_diseases_are_model_classes():
    assert set(simulate(6)["diseases"]) <= set(app.resources()[0]["classes"])


def case(text, facts=()):
    x, extra, _ = app.start_case(text)
    return {"x": x, "facts": extra | set(facts), "asked": 0, "skipped": []}


def test_parse_and_assess_a_roman_urdu_case():
    c = case("sar dard aur ulti hai, khansi nahi")
    assert (c["x"] == 1).sum() >= 2 and (c["x"] == -1).sum() >= 1
    r = app.assess(c)
    assert r["p"].sum() == pytest.approx(1)
    assert r["step"]["status"] in ("ask", "stop")


def test_no_symptom_asks_for_the_main_complaint():
    assert app.assess(case("khansi nahi"))["step"]["status"] == "need_main_complaint"


def test_dont_know_is_not_asked_again():
    c = case("bukhar aur sar dard")
    first = app.assess(c)["step"]["symptom"]
    c["skipped"].append(first)
    assert app.assess(c)["step"].get("symptom") != first


def test_no_answers_are_unknown_to_the_model_but_stay_in_the_case():
    c = case("bukhar aur sar dard")
    before = app.assess(c)["p"]
    q = app.assess(c)["step"]["symptom"]
    c["x"][q] = -1
    r = app.assess(c)
    assert np.allclose(r["p"], before) and app.assess(c)["step"].get("symptom") != q


def test_questions_continue_to_five_unless_emergency():
    c = case("bukhar aur sar dard")
    while (step := app.assess(c)["step"])["status"] == "ask":
        c["x"][step["symptom"]] = 1 if c["asked"] % 2 else -1
        c["asked"] += 1
    assert c["asked"] >= 5 or step["reason"] == "no_informative_question"
    assert app.assess(case("coma"))["step"]["reason"] == "emergency"


def test_emergency_symptom_stops_questions_and_overrides():
    r = app.assess(case("coma"))
    assert r["triage"]["level"] == "EMERGENCY" and r["step"]["reason"] == "emergency"


def test_vitals_raise_news2_and_chronic_facts():
    news, _, facts = app.vitals_assessment(
        {"respiration_rate": 30, "spo2": 88, "systolic_bp": 85, "pulse": 135, "temperature": 35.0,
         "on_oxygen": False, "consciousness": "A"}, 40, False)
    assert news["risk"] == "high" and "news2_high" in facts
    _, screen, facts = app.vitals_assessment({"systolic_bp": 200, "diastolic_bp": 125}, 40, False)
    assert "bp_crisis" in facts and screen["results"]["blood_pressure"]["category"] == "hypertensive crisis"
    assert app.vitals_assessment({}, 40, False) == (None, None, set())


def test_hub_alerts_and_prior_shift_carry_reason_and_expiry():
    sim = simulate(6)
    flags = app.alert_days(sim["counts"], "C2", "tuned")
    assert flags.shape == sim["counts"].shape and not flags[..., :11].any()
    o = sim["outbreaks"][0]
    k = sim["diseases"].index(o["disease"])
    day = int(np.flatnonzero(flags[o["district"], k])[0]) if flags[o["district"], k].any() else None
    if day is not None:
        shifts = app.active_shifts(sim, flags, o["district"], day)
        assert any(s["disease"] == o["disease"] and s["reason"] and s["expires"] for s in shifts)
    assert app.active_shifts(sim, np.zeros_like(flags), 0, 100) == []


def test_pages_include_patient_records_and_it_summarises_a_note():
    assert "Patient records" in app.PAGES
    out = app.summarise("45 year old male. BP 150/95. Bukhar hai\nPanadol 500mg 1 tablet TDS")
    assert out["facts"]["blood pressure"] == "150/95" and out["medicines"]["daily"]

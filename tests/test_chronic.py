import json

import numpy as np
import pandas as pd
import pytest

from ai.chronic_risk import NAME, R, TARGET, export, fit, screening_threshold, split
from ai.reasoning.chronic import (CHRONIC, RISK_FILE, age_band, blood_pressure, diabetes_risk, glucose, risk_probability,
                                  screen, trends)
from ai.reasoning.triage import triage

POSITIVE, NEGATIVE = "screen positive, confirm with a test", "screen negative"


@pytest.mark.parametrize("scheme,systolic,diastolic,category,positive", [
    ("ish_who", 129, 84, "normal", False),
    ("ish_who", 130, 70, "high-normal", False),
    ("ish_who", 120, 85, "high-normal", False),
    ("ish_who", 139, 89, "high-normal", False),
    ("ish_who", 140, 70, "grade 1 hypertension", True),
    ("ish_who", 120, 90, "grade 1 hypertension", True),
    ("ish_who", 159, 99, "grade 1 hypertension", True),
    ("ish_who", 160, 70, "grade 2 hypertension", True),
    ("ish_who", 120, 100, "grade 2 hypertension", True),
    ("ish_who", 180, 120, "grade 2 hypertension", True),
    ("ish_who", 181, 80, "hypertensive crisis", True),
    ("ish_who", 150, 121, "hypertensive crisis", True),
    ("acc_aha", 119, 79, "normal", False),
    ("acc_aha", 120, 79, "elevated", False),
    ("acc_aha", 129, 79, "elevated", False),
    ("acc_aha", 130, 70, "stage 1 hypertension", True),
    ("acc_aha", 119, 80, "stage 1 hypertension", True),
    ("acc_aha", 139, 89, "stage 1 hypertension", True),
    ("acc_aha", 140, 70, "stage 2 hypertension", True),
    ("acc_aha", 119, 90, "stage 2 hypertension", True),
    ("acc_aha", 180, 120, "stage 2 hypertension", True),
    ("acc_aha", 181, 80, "hypertensive crisis", True),
    ("acc_aha", 130, 121, "hypertensive crisis", True),
])
def test_blood_pressure_edges(scheme, systolic, diastolic, category, positive):
    r = blood_pressure(systolic, diastolic, scheme)
    assert (r["category"], r["screen"]) == (category, POSITIVE if positive else NEGATIVE)
    assert r["facts"] == (["bp_crisis"] if category == "hypertensive crisis" else [])


def test_default_scheme_is_140_over_90():
    assert blood_pressure(135, 85)["screen"] == NEGATIVE


@pytest.mark.parametrize("test,value,category,screened,facts", [
    *[(kind, *row) for kind in ("fasting_glucose", "random_glucose") for row in [
        (53, "severe low blood sugar", None, ["glucose_very_low"]),
        (54, "low blood sugar", None, ["glucose_low"]),
        (69, "low blood sugar", None, ["glucose_low"])]],
    ("fasting_glucose", 70, "normal", NEGATIVE, []),
    ("fasting_glucose", 99, "normal", NEGATIVE, []),
    ("fasting_glucose", 100, "prediabetes", POSITIVE, []),
    ("fasting_glucose", 110, "prediabetes", POSITIVE, []),
    ("fasting_glucose", 125, "prediabetes", POSITIVE, []),
    ("fasting_glucose", 126, "diabetes range", POSITIVE, []),
    ("random_glucose", 70, "below diabetes range", NEGATIVE, []),
    ("random_glucose", 199, "below diabetes range", NEGATIVE, []),
    ("random_glucose", 200, "diabetes range", POSITIVE, []),
    ("hba1c", 5.6, "normal", NEGATIVE, []),
    ("hba1c", 5.7, "prediabetes", POSITIVE, []),
    ("hba1c", 6.4, "prediabetes", POSITIVE, []),
    ("hba1c", 6.5, "diabetes range", POSITIVE, []),
])
def test_glucose_edges(test, value, category, screened, facts):
    r = glucose(value, test)
    assert (r["category"], r["screen"], r["facts"]) == (category, screened, facts)


@pytest.mark.parametrize("value,who_differs", [(99, False), (100, True), (109, True), (110, False)])
def test_who_fasting_cut_point_is_noted(value, who_differs):
    assert ("WHO" in (glucose(value, "fasting_glucose")["note"] or "")) is who_differs


@pytest.mark.parametrize("reading,symptoms,level", [
    ({"systolic_bp": 190, "diastolic_bp": 100}, set(), "URGENT"),
    ({"systolic_bp": 190, "diastolic_bp": 100}, {"slurred_speech"}, "EMERGENCY"),
    ({"systolic_bp": 150, "diastolic_bp": 125}, {"back_pain"}, "EMERGENCY"),
    ({"systolic_bp": 150, "diastolic_bp": 95}, {"back_pain"}, "ROUTINE"),
    ({"random_glucose": 69}, set(), "URGENT"),
    ({"fasting_glucose": 53}, set(), "EMERGENCY"),
    ({"fasting_glucose": 130}, set(), "ROUTINE"),
])
def test_screening_facts_reach_triage(reading, symptoms, level):
    assert triage(symptoms | set(screen([reading])["facts"]))["level"] == level


@pytest.mark.parametrize("values,rising", [
    ([120, 130, 140], True),
    ([150, 120, 130, 140], True),     # only the last three count
    ([120, None, 130, 140], True),    # a visit without the reading is skipped
    ([120, 130, 130], False),
    ([140, 130, 135], False),
    ([130, 140], False),
])
def test_trends(values, rising):
    for measure in CHRONIC["trend_measures"]:
        assert trends([{measure: v} for v in values]) == ([f"rising_{measure}"] if rising else [])


@pytest.mark.parametrize("patient,warned,facts", [
    ({"age": 17}, True, ["bp_crisis"]), ({"pregnant": True}, True, ["pregnancy_bp_severe"]),
    ({"age": 18}, False, ["bp_crisis"])])
def test_children_and_pregnancy_are_warned_but_facts_still_raised(patient, warned, facts):
    r = screen([{"systolic_bp": 200, "diastolic_bp": 100, "hba1c": None}], **patient)
    assert bool(r["warnings"]) is warned and r["facts"] == facts and list(r["results"]) == ["blood_pressure"]


WARNING_SIGNS = ["severe_headache", "blurred_and_distorted_vision", "visual_disturbances", "stomach_pain"]


@pytest.mark.parametrize("systolic,diastolic,symptoms,level,concludes", [
    (139, 89, [], "ROUTINE", None),
    (139, 89, ["severe_headache"], "ROUTINE", None),
    (140, 89, [], "URGENT", "possible_preeclampsia"),
    (120, 90, [], "URGENT", "possible_preeclampsia"),
    (159, 109, [], "URGENT", "possible_preeclampsia"),
    (159, 109, ["headache"], "URGENT", "possible_preeclampsia"),
    *[(140, 90, [s], "EMERGENCY", "possible_severe_preeclampsia") for s in WARNING_SIGNS],
    (160, 80, [], "EMERGENCY", "severe_hypertension_in_pregnancy"),
    (120, 110, [], "EMERGENCY", "severe_hypertension_in_pregnancy"),
    (200, 130, [], "EMERGENCY", "severe_hypertension_in_pregnancy"),
])
def test_pregnancy_blood_pressure_tiers(systolic, diastolic, symptoms, level, concludes):
    r = screen([{"systolic_bp": systolic, "diastolic_bp": diastolic}], pregnant=True)
    t = triage([*r["facts"], *symptoms])
    assert t["level"] == level and (concludes in [s["concludes"] for s in t["proof"]] if concludes else not t["proof"])


def test_pregnancy_thresholds_apply_only_when_pregnancy_is_recorded():
    visit = [{"systolic_bp": 150, "diastolic_bp": 95}]
    assert screen(visit, pregnant=False)["facts"] == screen(visit, pregnant=None)["facts"] == []
    assert screen(visit, pregnant=True)["facts"] == ["pregnancy_bp_high"]


@pytest.mark.parametrize("age,band", [(18, 1), (24, 1), (25, 2), (29, 2), (30, 3), (60, 9), (79, 12), (80, 13), (99, 13)])
def test_age_bands(age, band):
    assert age_band(age) == band


def synthetic(n=4000):
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.integers(0, 2, (n, len(R["features"]))).astype(float), columns=R["features"])
    data["BMI"], data["Age"] = rng.normal(28, 6, n).round(), rng.integers(1, 14, n)
    z = 1.5 * data["HighBP"] + 0.1 * (data["BMI"] - 28) + 0.2 * (data["Age"] - 7) - 2.5
    data[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return data


def test_exported_weights_give_the_same_risk(tmp_path):
    (X, y), (X_val, y_val), (X_test, _) = split(synthetic(), 42)
    model, lr, platt = fit(X, y, X_val, y_val)
    threshold = screening_threshold(risk_probability(model, X_val), y_val)
    export(model, threshold, tmp_path / "risk.json")
    loaded = json.loads((tmp_path / "risk.json").read_text(encoding="utf-8"))
    assert (loaded["name"], loaded["features"], loaded["threshold"]) == (NAME, R["features"], threshold)
    expected = platt.predict_proba(lr.decision_function(X_test)[:, None])[:, 1]
    np.testing.assert_allclose(risk_probability(loaded, X_test), expected, rtol=1e-10)
    assert (risk_probability(model, X_val)[y_val == 1] >= threshold).mean() >= R["target_sensitivity"]
    # recalibration undoes the class weights: the mean risk matches the share of positives it was fitted on
    assert abs(risk_probability(model, X_val).mean() - y_val.mean()) < 1e-3 < lr.predict_proba(X_val)[:, 1].mean() - y_val.mean()


ANSWERS = {"HighBP": 0, "HighChol": 0, "BMI": 22, "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
           "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "GenHlth": 1, "DiffWalk": 0, "Sex": 0}
SICK = ANSWERS | {"HighBP": 1, "HighChol": 1, "BMI": 38, "GenHlth": 5, "DiffWalk": 1}


def test_committed_model_has_the_configured_features_and_name():
    model = json.loads(RISK_FILE.read_text(encoding="utf-8"))
    assert model["features"] == R["features"] == [*ANSWERS, "Age"]
    assert model["name"] == "diabetes or prediabetes risk (screening only)" and len(model["weights"]) == 14


@pytest.mark.parametrize("answers,age,screened", [(ANSWERS, 22, NEGATIVE), (SICK, 65, POSITIVE)])
def test_risk_screen_never_diagnoses(answers, age, screened):
    r = diabetes_risk(answers, age)
    assert r["screen"] == screened and r["name"] == NAME and 0 < r["risk"] < 1
    assert set(r) == {"name", "version", "risk", "missing", "screen"}


@pytest.mark.parametrize("answers,age,pregnant,screened,missing", [
    (SICK, 17, None, "not applicable: adults only, not for pregnancy", []),
    (SICK, 30, True, "not applicable: adults only, not for pregnancy", []),
    (SICK, None, None, "not screened: answers missing", ["Age"]),
    ({k: v for k, v in SICK.items() if k != "BMI"}, 40, None, "not screened: answers missing", ["BMI"]),
])
def test_risk_screen_refuses_when_it_does_not_apply(answers, age, pregnant, screened, missing):
    r = diabetes_risk(answers, age, pregnant)
    assert (r["screen"], r["missing"], r["risk"]) == (screened, missing, None)

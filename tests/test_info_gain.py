import numpy as np
import pytest

from ai.config import CFG
from ai.conformal import NEED_PROMPT, case_result
from ai.infer_numpy import load_model, predict_proba
from ai.reasoning.info_gain import LIKELIHOODS, SYMPTOMS, information_gain, next_step

CONF = {"alphas": [0.1], "group_edges": [1], "pooled_q": [0.5], "group_q": [[0.5]], "min_present": 3}
IG = CFG["infogain"]
# two diseases, three symptoms: symptom 0 present or absent already, 1 separates the diseases, 2 does not
LIK = np.array([[0.9, 0.9], [0.95, 0.05], [0.5, 0.5]])
X = np.array([1, 0, 0])


def step(p=(0.5, 0.5), x=X, asked=0, level="ROUTINE", lik=LIK, conf=CONF):
    return next_step(np.array(p), x, conf, asked, level, lik=lik)


def test_asks_the_most_informative_unanswered_symptom():
    result = step()
    assert result["status"] == "ask" and result["symptom"] == 1 and result["gain"] > IG["min_gain_bits"]
    gain = information_gain(np.array([0.5, 0.5]), LIK)
    assert gain[1] == pytest.approx(1 - -(0.95 * np.log2(0.95) + 0.05 * np.log2(0.05))) and gain[2] == pytest.approx(0)


@pytest.mark.parametrize("kwargs,reason", [
    ({"level": "EMERGENCY"}, "emergency"),
    ({"level": "EMERGENCY", "x": np.zeros(3)}, "emergency"),
    ({"p": (0.9, 0.1), "asked": 3}, "single_disease"),
    ({"asked": 8}, "max_questions"),
    ({"lik": np.full((3, 2), 0.5)}, "no_informative_question"),
    ({"x": np.array([1, -1, 1])}, "no_informative_question"),  # nothing left to ask
])
def test_stop_rules(kwargs, reason):
    result = step(**kwargs)
    assert (result["status"], result["reason"]) == ("stop", reason)


@pytest.mark.parametrize("kwargs", [{"p": (0.9, 0.1), "asked": 2}, {"asked": 7}, {"level": "URGENT"}])
def test_keeps_asking_below_the_limits(kwargs):
    assert step(**kwargs)["status"] == "ask"


@pytest.mark.parametrize("x", [np.zeros(3), np.array([-1, 0, -1])])
def test_without_a_present_symptom_asks_for_the_main_complaint(x):
    for result in (case_result(np.array([0.9, 0.1]), x, CONF, 0.1), step(x=x)):
        assert result["status"] == "need_main_complaint"
        assert result["prompt"] == NEED_PROMPT == "Kya takleef hai? / What is the main complaint?"


def test_case_result_set_and_refer():
    assert case_result(np.array([0.3, 0.7]), X, {**CONF, "group_q": [[0.8]]}, 0.1) == {"status": "set", "diseases": [1, 0], "low_evidence": True}
    assert case_result(np.array([0.5, 0.5]), X, {**CONF, "group_q": [[0.4]]}, 0.1) == {"status": "refer", "diseases": [], "low_evidence": True}


def test_exported_likelihoods_drive_a_real_consultation():
    model = load_model("artifacts/model.json")
    assert SYMPTOMS == model["symptoms"] and LIKELIHOODS.shape == (131, 41)
    assert ((LIKELIHOODS > 0) & (LIKELIHOODS < 1)).all()
    x = np.zeros(131)
    x[SYMPTOMS.index("high_fever")] = 1
    p = predict_proba(model, x[None])[0]
    result = next_step(p, x, CONF, 0, "ROUTINE")
    assert result["status"] == "ask" and x[result["symptom"]] == 0


def test_consult_view_hides_no_answers_and_switches_off_answered_questions():
    from ai.reasoning.info_gain import consult_view
    seen, lik = consult_view(np.array([1, -1, 0]), skipped=[2], lik=LIK)
    assert seen.tolist() == [1, 0, 0] and not lik.any() and LIK.all()


@pytest.mark.parametrize("asked,level,status", [(3, "ROUTINE", "ask"), (4, "ROUTINE", "ask"), (5, "ROUTINE", "stop"),
                                                (3, "EMERGENCY", "stop")])
def test_app_step_waits_for_five_questions_unless_emergency(asked, level, status):
    from ai.reasoning.info_gain import app_step
    assert app_step(np.array([0.9, 0.1]), X, CONF, asked, level, lik=LIK)["status"] == status


def test_app_step_stops_when_nothing_informative_is_left():
    from ai.reasoning.info_gain import app_step
    assert app_step(np.array([0.9, 0.1]), X, CONF, 3, "ROUTINE", lik=np.full((3, 2), 0.5))["reason"] == "no_informative_question"

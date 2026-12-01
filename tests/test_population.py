import json
from datetime import date, timedelta

import numpy as np
import pytest

from ai.config import ROOT
from ai.conformal import case_result
from ai.population.ears import METHODS, c1, c2, c3, signals
from ai.population.evaluate import E, metrics, score, tune, windows
from ai.population.priors import shift_prior
from ai.population.simulator import LABEL, S, simulate

DENGUE = S["diseases"].index("Dengue")


@pytest.mark.parametrize("series,expected", [
    ([1, 2, 3, 4, 5, 6, 7, 10], 6 / np.sqrt(28 / 6)),   # baseline mean 4, sample sd sqrt(28/6)
    ([5] * 7 + [8], 3.0),                              # flat baseline: sd 0, floor 1
    ([5] * 7 + [5.5], 0.5),                            # the floor also applies to a small excess
    ([1, 2, 3, 4, 5, 6, 7, 1], -3 / np.sqrt(28 / 6)),  # below baseline is negative
])
def test_c1_on_hand_worked_series(series, expected):
    z = c1(series)
    assert z[-1] == pytest.approx(expected) and np.isnan(z[:7]).all()


def test_c1_baseline_is_the_previous_seven_days():
    assert c1([100, 1, 2, 3, 4, 5, 6, 7, 10])[-1] == pytest.approx(6 / np.sqrt(28 / 6))  # day 0 is outside


def test_c2_skips_the_two_days_before_the_day_tested():
    z = c2([1, 2, 3, 4, 5, 6, 7, 100, 100, 10])
    assert z[-1] == pytest.approx(6 / np.sqrt(28 / 6)) and np.isnan(z[:9]).all()


@pytest.mark.parametrize("tail,expected", [
    ([8, 7, 9], 2 + 1 + 3),     # C2 scores 3, 2, 4 -> excess over 1: 2, 1, 3
    ([8, 5, 9], 2 + 0 + 3),     # C2 scores 3, 0, 4 -> a score below 1 adds nothing
    ([5, 5, 5], 0),
])
def test_c3_sums_c2_excess_over_three_days(tail, expected):
    z = c3([5] * 9 + tail)
    assert z[-1] == pytest.approx(expected) and np.isnan(z[:-1]).all()


def test_scores_work_on_many_series_at_once_and_signals_ignore_nan():
    x = np.array([[5] * 7 + [8], [5] * 8])
    assert np.allclose(c1(x)[:, -1], [3.0, 0.0])
    assert signals(c1(x), 3.0).tolist() == [[False] * 7 + [True], [False] * 8]


def test_simulation_is_seeded_and_reproducible():
    a, b, other = simulate(6), simulate(6), simulate(7)
    assert np.array_equal(a["counts"], b["counts"]) and a["outbreaks"] == b["outbreaks"]
    assert not np.array_equal(a["counts"], other["counts"])


def test_simulation_shape_label_and_outbreak_count():
    sim = simulate(1)
    assert sim["counts"].shape == (8, 4, 180) and sim["simulated"] and sim["label"] == LABEL and "SIMULATED" in LABEL
    assert sim["diseases"] == ["Dengue", "Malaria", "Typhoid", "Gastroenteritis"]
    assert {len(simulate(s)["outbreaks"]) for s in range(1, 30)} <= set(range(10, 21))


def test_injected_outbreaks_have_known_start_days_and_do_not_overlap():
    sim = simulate(3)
    inside = windows(sim)
    assert inside.sum() == sum(o["end"] - o["start"] + 1 + E["tolerance"] for o in sim["outbreaks"])
    for o in sim["outbreaks"]:
        k = sim["diseases"].index(o["disease"])
        assert S["min_start"] <= o["start"] <= o["end"] < S["days"]
        assert S["duration"][0] <= o["end"] - o["start"] + 1 <= S["duration"][1]
        assert not inside[o["district"], k, o["start"] - 1] and inside[o["district"], k, o["start"]]
        assert inside[o["district"], k, o["end"] + E["tolerance"]]


def test_outbreaks_raise_counts_where_injected():
    sims = [simulate(s) for s in range(1, 6)]
    ratio = np.mean([s["counts"][windows(s)].mean() / s["counts"][~windows(s)].mean() for s in sims])
    assert ratio > 1.2


def test_normal_season_alone_creates_no_true_events():
    sim = simulate(2, n_outbreaks=0)
    counts = sim["counts"][:, DENGUE]
    assert sim["outbreaks"] == [] and not windows(sim).any()
    assert counts[:, 115:145].mean() > 1.8 * counts[:, :60].mean()   # the seasonal rise is there
    assert score(sim, np.ones(sim["counts"].shape, bool))[:2].tolist() == [0, 0]  # but there is nothing to detect


def test_false_alarm_and_detection_definition():
    sim = {"counts": np.zeros((1, 1, 40)), "diseases": ["Dengue"],
           "outbreaks": [{"district": 0, "disease": "Dengue", "start": 20, "end": 24}]}
    flags = np.zeros((1, 1, 40), bool)
    flags[0, 0, [5, 19, 27]] = True       # warm-up day (ignored), the day before the start, a day past end plus tolerance
    flags[0, 0, [22, 26]] = True          # inside the window; 26 is end + tolerance
    detected, n, false, risk, delay = score(sim, flags)
    assert (detected, n, false, delay) == (1, 1, 2, 2)           # first signal on day 22, start day 20
    assert risk == (40 - E["warmup"]) - (5 + E["tolerance"])      # days outside the window after the warm-up
    assert score(sim, np.zeros((1, 1, 40), bool))[[0, 4]].tolist() == [0, 0]
    flags[0, 0, [22, 26]] = False
    assert score(sim, flags)[0] == 0                             # signals only outside the window: missed


def test_metrics_average_delay_over_detected_only_and_report_the_count():
    m = metrics(np.array([3, 4, 5, 200, 6]))
    assert m["sensitivity"] == 0.75 and m["detected"] == "3/4" and m["false_per_100"] == 2.5
    assert m["days_to_detection"] == 2
    assert np.isnan(metrics(np.array([0, 4, 0, 100, 0]))["days_to_detection"])


def test_recorded_tuned_thresholds_are_what_tuning_finds():
    assert {m: tune(E["tune_seeds"], m) for m in METHODS} == E["tuned"]


ALERT = {"disease": "Dengue", "district": "D1", "raised": date(2025, 10, 1), "method": "C2"}
CLASSES = ["Cholera", "Dengue", "Malaria"]


def test_prior_shift_doubles_then_renormalises_and_explains_itself():
    r = shift_prior([0.5, 0.25, 0.25], CLASSES, [ALERT], "D1", date(2025, 10, 3))
    assert r["prior"] == pytest.approx([0.4, 0.4, 0.2]) and r["prior"].sum() == pytest.approx(1)
    (shift,) = r["shifts"]
    assert shift["expires"] == date(2025, 10, 15) and shift["factor"] == 2
    assert all(w in shift["reason"] for w in ("C2", "Dengue", "D1", "2025-10-01", "2025-10-15"))


@pytest.mark.parametrize("days,active", [(0, True), (13, True), (14, False), (30, False), (-1, False)])
def test_prior_shift_expires_after_14_days(days, active):
    r = shift_prior([0.5, 0.25, 0.25], CLASSES, [ALERT], "D1", ALERT["raised"] + timedelta(days=days))
    assert bool(r["shifts"]) is active and r["prior"].sum() == pytest.approx(1)
    assert np.allclose(r["prior"], [0.4, 0.4, 0.2] if active else [0.5, 0.25, 0.25])


def test_prior_shift_is_per_district_once_per_disease_and_uses_the_latest_alert():
    later = {**ALERT, "raised": date(2025, 10, 5)}
    r = shift_prior([0.2, 0.4, 0.4], CLASSES, [ALERT, later, {**ALERT, "district": "D2"}], "D1", date(2025, 10, 6))
    assert r["factors"].tolist() == [1, 2, 1] and len(r["shifts"]) == 1
    assert r["shifts"][0]["expires"] == date(2025, 10, 19)
    assert shift_prior([0.2, 0.4, 0.4], CLASSES, [ALERT], "D3", ALERT["raised"])["shifts"] == []


def test_tracked_diseases_are_model_classes():
    classes = json.loads((ROOT / "artifacts" / "model.json").read_text(encoding="utf-8"))["classes"]
    assert set(S["diseases"]) <= set(classes)


CONF = {"alphas": [0.1], "group_edges": [1], "group_q": [[0.7]], "min_present": 1}
X = np.array([1.0, 0, 0])


def test_shifted_conformal_set_is_the_union_and_never_drops_a_disease():
    p = np.array([0.45, 0.35, 0.20])
    assert case_result(p, X, CONF, 0.1)["diseases"] == [0, 1]                    # 1 - p <= 0.7: p >= 0.3
    r = case_result(p, X, CONF, 0.1, factors=np.array([1, 1, 4.0]))              # shifted p = [.28, .22, .50]: alone only class 2
    assert r["diseases"] == [2, 0, 1]                                           # the union keeps 0 and 1
    assert case_result(p, X, CONF, 0.1, factors=np.ones(3)) == case_result(p, X, CONF, 0.1)

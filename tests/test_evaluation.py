import json

import numpy as np
import pytest

from ai.experiments.common import Run, claim_test, finish_test, plt, pretty, summarise
from ai.experiments.accuracy import add_wrong
from ai.experiments.conformal_exp import flag_rates
from ai.experiments.questions import Q, consult
from ai.metrics import reliability


def test_second_test_run_is_refused(tmp_path):
    marker = tmp_path / "test_used.json"
    claim_test(marker)
    assert "started" in json.loads(marker.read_text())
    with pytest.raises(SystemExit, match="already used"):
        claim_test(marker)
    finish_test(marker)
    assert set(json.loads(marker.read_text())) == {"started", "finished"}


def test_reliability_hand_example():
    p, y = np.array([[0.9, 0.1], [0.6, 0.4], [0.65, 0.35]]), np.array([0, 1, 0])
    conf, acc, n = reliability(p, y, bins=10)
    assert n.tolist() == [0] * 6 + [2, 0, 0, 1]
    np.testing.assert_allclose([conf[6], acc[6], conf[9], acc[9]], [0.625, 0.5, 0.9, 1.0])


def test_flag_rate_on_toy_sets():
    sets = np.array([[0, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 0]], bool)
    r = flag_rates(sets, np.array([True, True, False, False]), large=3)
    assert (r["unseen_flagged"], r["unseen_refer"], r["unseen_large"], r["known_flagged"]) == (1.0, 0.5, 0.5, 0.0)
    assert r["unseen_set_size"] == 1.5


def test_wrong_symptoms_are_new_and_nested():
    true = np.tile([1, 1, 0, 0, 0, 0], (4, 1))
    seen = np.tile([1, 0, 0, 0, 0, 0], (4, 1)).astype(np.float32)
    one, two = add_wrong(seen, true, 1, 3), add_wrong(seen, true, 2, 3)
    assert ((one - seen) == 1).sum(axis=1).tolist() == [1] * 4 and ((two - seen) == 1).sum(axis=1).tolist() == [2] * 4
    assert (one[:, :2] == seen[:, :2]).all() and ((two - one) >= 0).all()


def test_question_runner_answers_from_the_truth_on_a_toy_model():
    n, truth = 12, np.zeros(12, int)
    truth[[0, 3, 5]] = 1
    x0 = np.zeros(n, np.float32)
    x0[0] = 1
    common = np.arange(n)[::-1]
    states = consult("most common first", lambda X: np.full((len(X), 3), 1 / 3), None, None, x0, truth, common, stop=False)
    last = states[-1]
    assert len(states) == Q["checkpoints"][-1] + 1
    assert (last[[11, 10, 9, 8, 7, 6]] == -1).all() and last[0] == 1 and (last == 0).sum() == n - 7


def test_summary_and_figure_files_are_written(tmp_path):
    import pandas as pd
    agg = summarise(pd.DataFrame({"g": ["a", "a"], "v": [1.0, 3.0]}), ["g"], ["v"])
    assert agg.v_mean[0] == 2.0 and pretty(agg).v[0] == "2.000 ± 1.414"
    run = Run("val", tmp_path)
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    run.figure("toy", fig)
    run.table("toy", agg, show=False)
    assert (tmp_path / "figures" / "toy.png").stat().st_size > 0 and (tmp_path / "toy.csv").exists()

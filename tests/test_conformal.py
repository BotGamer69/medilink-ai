import subprocess
import sys

import numpy as np
import pytest

from ai.config import ROOT
from ai.conformal import calibrate, group_of, predict_sets, quantile

NINE = np.array([0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6])


# n = 9: rank ceil(10 * (1 - alpha)); at alpha 0.05 that is rank 10 > 9, too few points
@pytest.mark.parametrize("alpha, q", [(0.05, 1.0), (0.1, 0.9), (0.2, 0.8), (0.25, 0.8), (0.5, 0.5)])
def test_quantile_hand_worked(alpha, q):
    assert quantile(NINE, alpha) == q


def test_no_calibration_points_keeps_every_class():
    assert quantile(np.array([]), 0.1) == 1.0


def test_groups():
    assert group_of(np.arange(8), [1, 3, 5]).tolist() == [-1, 0, 0, 1, 1, 2, 2, 2]


def test_group_with_few_patients_falls_back_to_pooled():
    # group 0: 3 patients with 10 copies each; group 1: 25 patients
    patient = np.r_[np.repeat(np.arange(3), 10), np.arange(3, 28)]
    known = np.r_[np.full(30, 1), np.full(25, 3)]
    p_true = np.r_[np.linspace(0.1, 0.4, 30), np.linspace(0.8, 0.99, 25)]
    p = np.c_[p_true, 1 - p_true]
    conf = calibrate(p, np.zeros(55, int), known, patient, [0.1, 0.2], [1, 3], 20)
    assert conf["group_patients"] == [3, 25]
    assert conf["group_q"][0] == conf["pooled_q"]
    assert conf["group_q"][1] == [quantile(1 - p_true[30:], a) for a in (0.1, 0.2)] != conf["pooled_q"]


def test_empty_set_means_refer():
    conf = {"alphas": [0.1], "group_edges": [1, 3], "pooled_q": [0.9], "group_q": [[0.5], [0.8]]}
    p = np.array([[0.6, 0.3, 0.1], [0.4, 0.3, 0.3], [0.4, 0.3, 0.3], [0.9, 0.05, 0.05]])
    known = np.array([1, 1, 3, 0])
    sets = predict_sets(p, known, conf, 0.1)
    assert sets.tolist() == [[True, False, False],
                             [False, False, False],  # nothing reaches the threshold: refer
                             [True, True, True],     # the 3+ group has a looser threshold
                             [False, False, False]]  # no known symptom: refer
    assert predict_sets(p, known, conf, 0.1, mondrian=False).sum(axis=1).tolist() == [3, 3, 3, 0]


def test_runtime_modules_need_numpy_only():
    code = ("import sys, ai.conformal, ai.infer_numpy, ai.explain, ai.reasoning.csp, ai.reasoning.info_gain, "
            "ai.reasoning.news2, ai.reasoning.triage, ai.reasoning.symptom_parser; "
            "print([m for m in ('torch', 'pandas', 'sklearn') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"

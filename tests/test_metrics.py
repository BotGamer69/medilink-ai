import numpy as np
import pytest

from ai.metrics import ece, top_k

P = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5], [0.4, 0.35, 0.25]])
Y = np.array([0, 2, 1, 2])


@pytest.mark.parametrize("k, expected", [(1, 0.25), (2, 0.75), (3, 1.0)])
def test_top_k(k, expected):
    assert top_k(P, Y, k) == expected


def test_ece_by_hand():
    # two bins: conf 0.9 (2 rows, both right) gap 0.1; conf 0.6 (2 rows, one right) gap 0.1
    # ECE = 0.5 * 0.1 + 0.5 * 0.1 = 0.1
    proba = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    assert ece(proba, np.array([0, 0, 0, 1])) == pytest.approx(0.1)


def test_ece_perfectly_calibrated():
    proba = np.array([[1.0, 0.0]] * 4 + [[0.5, 0.5]] * 2)
    assert ece(proba, np.array([0, 0, 0, 0, 0, 1])) == pytest.approx(0.0)


def test_ece_confident_and_wrong():
    assert ece(np.array([[1.0, 0.0]] * 3), np.array([1, 1, 1])) == pytest.approx(1.0)

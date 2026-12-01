import numpy as np
import pytest

from ai.calibrate import fit_temperature, nll, softmax


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    z = np.array([[2.0, 0.0, -1.0], [100.0, 0.0, 0.0]])
    np.testing.assert_allclose(softmax(z).sum(axis=1), 1.0)
    assert softmax(z, 3.0)[0].max() < softmax(z)[0].max()


def test_nll_matches_log_of_softmax():
    z, y = np.random.default_rng(0).normal(size=(20, 5)), np.arange(20) % 5
    assert nll(z, y) == pytest.approx(-np.log(softmax(z)[np.arange(20), y]).mean())


@pytest.mark.parametrize("scale", [0.2, 1.0, 5.0])  # under-confident, as is, over-confident logits
def test_temperature_never_raises_nll_and_keeps_ranking(scale):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 6, 300)
    z = (rng.normal(size=(300, 6)) + 1.5 * np.eye(6)[y]) * scale
    T = fit_temperature(z, y)
    assert nll(z, y, T) <= nll(z, y)
    np.testing.assert_array_equal(np.argsort(softmax(z, T), axis=1), np.argsort(z, axis=1))

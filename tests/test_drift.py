import numpy as np
import pytest

from ai.drift import D, first_alert, live_setup, outcomes, rolling, signals, simulate, tune

START = D["reference"] + D["window"] - 1  # case index of the first full window


@pytest.fixture(scope="module")
def live():
    return live_setup()


def stream_signals(live, seed, kind="stable", noise=0.0):
    proba, conf, X, y = live
    return signals(*outcomes(proba, conf, *simulate(X, y, seed, kind, noise=noise)))


def test_rolling_hand_worked():
    np.testing.assert_allclose(rolling(np.array([1.0, 2.0, 3.0, 4.0]), 2), [1.5, 2.5, 3.5])
    np.testing.assert_allclose(rolling(np.array([[1.0, 0.0], [3.0, 2.0]]), 2), [[2.0, 1.0]])


def test_constant_stream_gives_zero_signals():
    n = 500
    present = np.tile([1.0, 0.0, 1.0], (n, 1))
    sig = signals(np.ones(n), np.full(n, 2.0), np.zeros(n), present)
    assert all(np.allclose(v, 0) for v in sig.values()) and len(sig["refer"]) == n - START


@pytest.mark.parametrize("name", ["agreement", "set_size", "refer", "symptoms"])
def test_first_alert_names_the_signal_and_case(name):
    sig = {s: np.zeros(50) for s in ("agreement", "set_size", "refer", "symptoms")}
    sig[name][7:] = 1.0
    assert first_alert(sig, dict.fromkeys(sig, 0.5)) == (START + 7, name)
    assert first_alert(sig, dict.fromkeys(sig, 2.0)) == (None, None)


def test_simulated_labels_and_new_disease_timing(live):
    _, _, X, y = live
    new = int(y[0])
    rows, labels = simulate(X, y, 1, "new", new=new)
    assert not (labels[:D["change"]] == new).any() and (labels[D["change"]:] == new).mean() > 0.2
    assert set(np.unique(rows)) <= {-1, 0, 1}
    _, clean = simulate(X, y, 1)
    _, noisy = simulate(X, y, 1, noise=1.0)
    assert not (clean == noisy).any()  # every noisy label is a different disease


def test_config_thresholds_match_tuning(live):
    assert tune([stream_signals(live, s) for s in D["tune_seeds"]]) == D["thresholds"]


@pytest.mark.parametrize("seed", D["tune_seeds"])
def test_alert_quiet_on_stable_and_fires_after_symptom_mix_change(live, seed):
    assert first_alert(stream_signals(live, seed)) == (None, None)
    case, _ = first_alert(stream_signals(live, seed, "mix"))
    assert case is not None and case >= D["change"]


def test_alert_fires_when_agreement_collapses(live):
    proba, conf, X, y = live
    rows, labels = simulate(X, y, 1)
    labels[D["change"]:] = (labels[D["change"]:] + 1) % 41  # the doctor now names another disease every time
    case, name = first_alert(signals(*outcomes(proba, conf, rows, labels)))
    assert name == "agreement" and D["change"] <= case < D["change"] + D["window"]

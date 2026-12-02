import numpy as np
import pytest

from ai.data_prep import load_splits
from ai.config import CFG
from ai.federated import clip, dirichlet_split, fedavg, federate, get_params, local_train, norm, streams
from ai.tristate_net import make_net


RECIPE = {"lr": 0.003, "epochs": 2, "copies": 3, "batch": 32}


@pytest.fixture(scope="module")
def train():
    return load_splits(42)[0]["train"]


def test_weighted_average_hand_worked():
    # clinic A (1 patient) sends [1, 2] and [[0]]; clinic B (3 patients) sends [4, 8] and [[4]]
    out = fedavg([[np.array([1.0, 2.0]), np.array([[0.0]])], [np.array([4.0, 8.0]), np.array([[4.0]])]], [1, 3])
    np.testing.assert_allclose(out[0], [0.25 * 1 + 0.75 * 4, 0.25 * 2 + 0.75 * 8])  # [3.25, 6.5]
    np.testing.assert_allclose(out[1], [[3.0]])


def test_one_clinic_round_equals_plain_local_training(train):
    X, y = train
    fed, _ = federate([(X, y)], 42, RECIPE, rounds=1)
    plain = local_train(make_net(42), X, y, *streams(42, 0), **RECIPE)
    for a, b in zip(get_params(fed), get_params(plain)):
        np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 5.0])
@pytest.mark.parametrize("seed, other", [(42, 43), ([42, 1], [42, 2])])  # split seed, or split and partition seed
def test_split_is_seeded_with_min_patients(train, alpha, seed, other):
    y = train[1]
    clinic = dirichlet_split(y, seed, alpha)
    np.testing.assert_array_equal(clinic, dirichlet_split(y, seed, alpha))
    assert not np.array_equal(clinic, dirichlet_split(y, other, alpha))
    assert clinic.shape == y.shape and np.bincount(clinic, minlength=8).min() >= 5


def test_split_keeps_every_patient_in_one_clinic(train):
    X, y = train
    clinic = dirichlet_split(y, 42)
    rows = [{r.tobytes() for r in X[clinic == k]} for k in range(8)]
    assert sum(map(len, rows)) == len(X) == len(set().union(*rows))  # unique patients, none shared


def test_small_alpha_concentrates_diseases(train):
    y = train[1]
    spread = [np.mean([len(np.unique(dirichlet_split(y, 42, a)[y == d])) for d in np.unique(y)]) for a in (0.1, 100)]
    assert spread[0] < spread[1]


@pytest.mark.parametrize("scale, expected", [(10.0, 1.0), (0.01, None)])
def test_clip_bounds_update_norm(scale, expected):
    update = [scale * np.random.default_rng(0).normal(size=(4, 3)), scale * np.ones(5)]
    clipped = clip(update, 1.0)
    assert norm(clipped) == pytest.approx(expected or norm(update))


def test_clipped_run_adds_noise_scaled_to_the_update_bound(train):
    X, y = train
    start = get_params(make_net(42))
    plain = get_params(federate([(X, y)], 42, RECIPE, rounds=1)[0])
    noisy = get_params(federate([(X, y)], 42, RECIPE, rounds=1, clipped=True)[0])
    bound = CFG["federated"]["clip"] * norm([a - b for a, b in zip(plain, start)])  # one clinic: its norm is the median
    diff = np.concatenate([(a - b).ravel() for a, b in zip(noisy, plain)])
    assert np.std(diff) == pytest.approx(CFG["federated"]["noise"] * bound, rel=0.05)

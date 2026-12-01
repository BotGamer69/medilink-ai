import numpy as np
import pandas as pd
import pytest
import torch

from ai.baselines import ShiftedNB, masked_train, nb_proba, save_nb
from ai.calibrate import nll
from ai.data_prep import load_splits
from ai.masking import eval_mask
from ai.tristate_net import NB, NET, es_val, load_net, make_net, predict_logits, save_net, select_main, train_net


@pytest.fixture(scope="module")
def data():
    parts, classes = load_splits(42)
    return parts, classes, es_val(*parts["val"])


@pytest.fixture(scope="module")
def short_run(data):
    parts, _, (Xv, yv) = data
    return train_net(*parts["train"], Xv, yv, 42, epochs=15, patience=5)


def test_shape():
    net = make_net(0)
    assert [p.shape[::-1] for p in net.parameters() if p.dim() == 2] == [(131, 128), (128, 64), (64, 41)]
    assert predict_logits(net, np.zeros((3, 131))).shape == (3, 41)


def test_same_seed_same_weights(data, short_run):
    parts, _, (Xv, yv) = data
    again, _ = train_net(*parts["train"], Xv, yv, 42, epochs=15, patience=5)
    for a, b in zip(short_run[0].parameters(), again.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_training_lowers_val_loss(data, short_run):
    _, _, (Xv, yv) = data
    assert nll(predict_logits(short_run[0], Xv), yv) < nll(predict_logits(make_net(42), Xv), yv)


def test_early_stopping_restores_best_weights(data):
    parts, _, (Xv, yv) = data
    net, hist = train_net(*parts["train"], Xv, yv, 42, epochs=300, patience=2)
    assert len(hist) < 300 and np.argmin(hist) == len(hist) - 3  # stopped 2 epochs after the best one
    assert nll(predict_logits(net, Xv), yv) == pytest.approx(min(hist))


def test_saved_net_reloads_identically(tmp_path, data, short_run):
    _, classes, (Xv, _) = data
    save_net(tmp_path / "net.pt", short_run[0], 0.8, ["s"] * 131, classes)
    net, meta = load_net(tmp_path / "net.pt")
    np.testing.assert_array_equal(predict_logits(net, Xv), predict_logits(short_run[0], Xv))
    assert meta["temperature"] == 0.8 and meta["classes"] == classes and meta["version"]


def test_saved_naive_bayes_matches_sklearn(tmp_path, data):
    parts, classes, _ = data
    model = ShiftedNB().fit(*masked_train(*parts["train"], 42, copies=2))
    save_nb(model, tmp_path / "nb.npz", [f"s{i}" for i in range(131)], classes)
    X = eval_mask(parts["val"][0], 0.5, 7)
    nb = dict(np.load(tmp_path / "nb.npz"))
    np.testing.assert_allclose(nb_proba(nb, X), model.predict_proba(X), atol=1e-12)
    assert list(nb["classes"]) == classes


def _agg(net_top3_50, net_top1, net_std, nb_top1, nb_std, net_ece, nb_ece):
    rows = [(NET, 0.5, 0.0, 0, net_top3_50, net_ece), (NET, 0.75, net_top1, net_std, 0.9, net_ece),
            (NB, 0.5, 0.0, 0, 0.998, nb_ece), (NB, 0.75, nb_top1, nb_std, 0.84, nb_ece)]
    return pd.DataFrame(rows, columns=["model", "hidden", "top1_mean", "top1_std", "top3_mean", "ece_mean"])


@pytest.mark.parametrize("agg, winner", [
    (_agg(0.97, 0.80, 0.02, 0.55, 0.02, 0.01, 0.1), NB),   # net does not qualify
    (_agg(0.99, 0.60, 0.02, 0.55, 0.01, 0.20, 0.1), NET),  # clear top-1 gain
    (_agg(0.99, 0.50, 0.02, 0.55, 0.01, 0.01, 0.1), NB),   # clear top-1 loss
    (_agg(0.99, 0.56, 0.02, 0.55, 0.01, 0.05, 0.1), NET),  # within one std: lower ECE wins
    (_agg(0.99, 0.56, 0.02, 0.55, 0.01, 0.15, 0.1), NB),
])
def test_selection_rule(agg, winner):
    assert select_main(agg)[0] == winner
